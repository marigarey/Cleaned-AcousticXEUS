"""Actual intermediate-layer termination for the pinned PhoneticXEUS encoder."""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.models.phoneticxeus import EXPECTED_INTERCTC_LAYERS


@dataclass(frozen=True)
class TruncatedOutput:
  """A pre-conditioning encoder state produced without executing later blocks."""

  representation: np.ndarray
  logits: np.ndarray | None
  layer: int
  executed_layers: tuple[int, ...]
  frame_timestamps_sec: np.ndarray
  metadata: dict[str, Any]


def _tensor(value: Any):
  import torch

  while isinstance(value, (tuple, list)):
    value = value[0]
  if not isinstance(value, torch.Tensor):
    raise TypeError(f"Encoder hook returned {type(value).__name__}, not a tensor")
  return value


def _sync(device: str) -> None:
  if device.startswith("cuda"):
    import torch

    torch.cuda.synchronize(device)


def _checkpoint_identity(recognizer: Any) -> str:
  """Require identity retained by an earlier successful validation."""
  try:
    identity = recognizer.verified_checkpoint_sha256
  except AttributeError as exc:
    raise RuntimeError(
      "Recognizer does not retain a verified checkpoint identity"
    ) from exc
  if not isinstance(identity, str) or not identity:
    raise RuntimeError("Recognizer checkpoint identity is not verified")
  return identity


def validate_truncation_architecture(recognizer: Any, layer: int) -> dict[str, Any]:
  """Fail closed unless the loaded upstream graph has the inspected early-stop API."""
  core = recognizer._model.model
  encoder = core.encoder
  blocks = encoder.encoders
  if (
    not isinstance(layer, int)
    or isinstance(layer, bool)
    or not 1 <= layer <= len(blocks)
  ):
    raise ValueError(f"Exit layer must be within 1..{len(blocks)}, got {layer!r}")
  required = ("_apply_preprocessing", "ctc", "frontend", "points_by_frames")
  missing = [name for name in required if not hasattr(core, name)]
  if missing:
    raise RuntimeError(f"Backbone lacks required components: {missing}")
  parameters = inspect.signature(encoder.forward).parameters
  if (
    "max_layer" not in parameters
    or "ctc" not in parameters
    or "masks" not in parameters
  ):
    raise RuntimeError(
      "Encoder does not expose the verified max_layer/ctc/masks execution contract"
    )
  if core.training or encoder.training:
    raise RuntimeError("Truncated inference requires eval mode")
  if bool(getattr(core, "weighted_sum", False)):
    raise RuntimeError("Weighted-sum encoders require every layer and cannot truncate")
  interctc = tuple(int(value) for value in encoder.interctc_layer_idx)
  if interctc != EXPECTED_INTERCTC_LAYERS or not encoder.interctc_use_conditioning:
    raise RuntimeError(
      "Truncation was validated only for corrected self-conditioned layers "
      f"{EXPECTED_INTERCTC_LAYERS}; got {interctc}"
    )
  if encoder.conditioning_layer is None:
    raise RuntimeError("Self-conditioned encoder has no conditioning projection")
  return {
    "encoder_layers": len(blocks),
    "intermediate_ctc_layers": list(interctc),
    "exit_layer": layer,
    "exit_representation_semantics": (
      "encoder_block_output_before_interctc_conditioning"
    ),
  }


def _geometry(core: Any) -> tuple[int, int]:
  stride = receptive_field = 1
  for block in core.frontend.layers:
    receptive_field += (int(block.kernel_size) - 1) * stride
    stride *= int(block.stride)
  if stride != int(core.points_by_frames()):
    raise RuntimeError("Frontend stride disagrees with points_by_frames()")
  return stride, receptive_field


def _execute_backbone(
  recognizer: Any,
  waveform: np.ndarray,
  *,
  layer: int,
  sampling_rate: int = 16_000,
  truncate: bool,
  profile_components: bool,
  project_exit: bool = True,
) -> TruncatedOutput:
  import torch

  if getattr(recognizer, "_fixed_only", False) and (
    not truncate or layer != 12 or project_exit
  ):
    raise RuntimeError("Relocated recognizer only supports the layer-12 hidden state")
  architecture = validate_truncation_architecture(recognizer, layer)
  checkpoint_identity = _checkpoint_identity(recognizer)
  core = recognizer._model.model
  stride, receptive_field = _geometry(core)
  component_latency: dict[str, float] = {}

  def stage(name: str, call):
    if not profile_components:
      return call()
    _sync(recognizer._device)
    started = time.perf_counter()
    result = call()
    _sync(recognizer._device)
    component_latency[name] = time.perf_counter() - started
    return result

  def prepare_input():
    values = recognizer._validate_waveform(waveform, sampling_rate)
    padded = np.pad(values, (0, max(0, receptive_field - len(values))))
    frames = max(0, 1 + (len(values) - receptive_field) // stride)
    speech = torch.from_numpy(padded).unsqueeze(0).to(recognizer._device)
    lengths = torch.tensor([len(padded)], device=speech.device)
    return values, frames, speech, lengths

  values, frames, speech, lengths = stage("input_preparation_sec", prepare_input)
  captured: list[Any] = []
  captured_logits: list[Any] = []
  executed: list[int] = []
  selected_executed = False
  handles = []

  class ExitCaptured(Exception):
    """Return from the verified encoder before the unused exit feedback."""

  def capture_selected(_module: Any, _inputs: Any, output: Any) -> None:
    nonlocal selected_executed
    selected_executed = True
    captured.append(_tensor(output).detach())
    if not project_exit:
      raise ExitCaptured

  def capture_selected_logits(_module: Any, _inputs: Any, output: Any) -> None:
    if selected_executed and not captured_logits:
      captured_logits.append(_tensor(output).detach())

  def mark_execution(number: int):
    def hook(_module: Any, _inputs: Any, _output: Any) -> None:
      executed.append(number)

    return hook

  for number, block in enumerate(core.encoder.encoders, 1):
    handles.append(block.register_forward_hook(mark_execution(number)))
  handles.append(
    core.encoder.encoders[layer - 1].register_forward_hook(capture_selected)
  )
  if project_exit:
    handles.append(core.ctc.ctc_lo.register_forward_hook(capture_selected_logits))

  def encode():
    try:
      core.encoder(
        features,
        feature_lengths,
        masks=padding,
        ctc=core.ctc,
        max_layer=layer if truncate else None,
      )
    except ExitCaptured:
      if not truncate or project_exit:
        raise

  try:
    with torch.inference_mode():
      features, feature_lengths = stage(
        "preprocessing_sec", lambda: core._apply_preprocessing(speech, lengths)
      )
      padding = (
        torch.arange(features.shape[1], device=features.device)[None, :]
        >= feature_lengths[:, None]
      )
      stage("encoder_execution_sec", encode)
  finally:
    for handle in handles:
      handle.remove()
  if len(captured) != 1:
    raise RuntimeError(f"Expected one exit representation, captured {len(captured)}")
  expected_execution = tuple(
    range(1, layer + 1 if truncate else len(core.encoder.encoders) + 1)
  )
  if tuple(executed) != expected_execution:
    raise RuntimeError(f"Unexpected encoder blocks executed: {executed}")
  hidden = captured[0][:, :frames]
  if not project_exit:
    logits = None
  elif layer in EXPECTED_INTERCTC_LAYERS:
    if len(captured_logits) != 1:
      raise RuntimeError(
        f"Expected one selected-layer CTC projection, captured {len(captured_logits)}"
      )
    logits = captured_logits[0][:, :frames]
    if profile_components:
      with torch.inference_mode():
        profiled_logits = stage("ctc_projection_sec", lambda: core.ctc.ctc_lo(hidden))
      if not torch.equal(profiled_logits, logits):
        raise RuntimeError("Profiled CTC projection differs from encoder projection")
  else:
    with torch.inference_mode():
      logits = stage("ctc_projection_sec", lambda: core.ctc.ctc_lo(hidden))

  def materialize():
    representation = hidden[0].float().cpu().numpy()
    projected = None if logits is None else logits[0].float().cpu().numpy()
    timestamps = (
      np.arange(frames, dtype=np.float64) * stride + receptive_field / 2
    ) / sampling_rate
    return representation, projected, timestamps

  representation, projected, timestamps = stage(
    "output_materialization_sec", materialize
  )
  return TruncatedOutput(
    representation=representation,
    logits=projected,
    layer=layer,
    executed_layers=expected_execution,
    frame_timestamps_sec=timestamps,
    metadata={
      **architecture,
      "actual_truncated_execution": truncate,
      "after_norm_applied_to_exit_representation": False,
      "selected_layer_conditioning_applied_to_exit_representation": False,
      "exit_ctc_projection_computed": project_exit,
      "earlier_interctc_conditioning_preserved": True,
      "model_input_samples": len(values),
      "valid_frames": frames,
      "stride_samples": stride,
      "receptive_field_samples": receptive_field,
      "checkpoint_sha256": checkpoint_identity,
      "checkpoint_identity_reused_without_hashing": True,
      "component_latency_sec": component_latency or None,
    },
  )


def truncate_backbone(
  recognizer: Any,
  waveform: np.ndarray,
  *,
  layer: int,
  sampling_rate: int = 16_000,
  profile_components: bool = False,
  project_exit: bool = True,
) -> TruncatedOutput:
  """Execute preprocessing and encoder blocks 1..``layer``, then stop.

  The returned state is captured directly from the selected block. This matches
  Phase 3's representation semantics: at intermediate-CTC layers the state is
  captured before posterior feedback is added. Earlier self-conditioning steps
  are still executed, so the selected representation retains its full context.
  """
  return _execute_backbone(
    recognizer,
    waveform,
    layer=layer,
    sampling_rate=sampling_rate,
    truncate=True,
    profile_components=profile_components,
    project_exit=project_exit,
  )


def full_backbone_to_layer(
  recognizer: Any,
  waveform: np.ndarray,
  *,
  layer: int,
  sampling_rate: int = 16_000,
  profile_components: bool = False,
) -> TruncatedOutput:
  """Execute the full encoder while returning the selected pre-feedback state."""
  return _execute_backbone(
    recognizer,
    waveform,
    layer=layer,
    sampling_rate=sampling_rate,
    truncate=False,
    profile_components=profile_components,
  )


def executed_parameter_count(
  recognizer: Any, layer: int, *, project_exit: bool = True
) -> dict[str, int | float]:
  """Distinguish resident parameters from each path's executed parameters."""
  validate_truncation_architecture(recognizer, layer)
  core = recognizer._model.model
  resident = sum(parameter.numel() for parameter in recognizer._model.parameters())

  def count(executed_layers: int) -> int:
    modules = [
      core.frontend,
      core.normalize,
      core.preencoder,
      core.encoder.embed,
      *list(core.encoder.encoders)[:executed_layers],
      core.ctc,
    ]
    if project_exit or executed_layers == len(core.encoder.encoders):
      modules.append(core.encoder.after_norm)
    if any(index <= executed_layers for index in EXPECTED_INTERCTC_LAYERS):
      modules.append(core.encoder.conditioning_layer)
    unique = {}
    for module in modules:
      if module is None:
        continue
      for parameter in module.parameters():
        unique[id(parameter)] = parameter
    return sum(parameter.numel() for parameter in unique.values())

  full = count(len(core.encoder.encoders))
  truncated = count(layer)
  reduction = full - truncated
  return {
    "resident_parameters": resident,
    "full_executed_parameters": full,
    "truncated_executed_parameters": truncated,
    "executed_parameter_reduction": reduction,
    "executed_parameter_reduction_percent": 100 * reduction / full,
    # Compatibility aliases for the original Phase 4 report schema.
    "total_parameters": resident,
    "executed_parameters": truncated,
  }
