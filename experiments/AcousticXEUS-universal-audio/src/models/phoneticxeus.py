"""Pinned, unmodified Hugging Face PhoneticXEUS integration."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np

from .base import BasePhoneRecognizer, ModelMetadata, Transcription

MODEL_ID = "changelinglab/PhoneticXeus"
MODEL_REVISION = "3a8d860fa68f8936ceb4196651221215bab9dae4"
UPSTREAM_SOURCE_REVISION = "42c114917e669d979252cb9c30eec186135d9d0b"
EXPECTED_INTERCTC_LAYERS = (4, 8, 12)
CHECKPOINT_SHA256 = "ad58bf20a60e9d0380327bd8b2d0e8e90a9b8de2adccbfb479f9b21ea85eda18"
SNAPSHOT_PATTERNS = (
  "config.json",
  "configuration_phoneticxeus.py",
  "modeling_phoneticxeus.py",
  "model.safetensors",
  "ipa_vocab.json",
  "pxeus/**",
)


class DeviceError(RuntimeError):
  pass


def resolve_device(requested: str) -> str:
  import torch

  value = requested.lower()
  if value == "auto":
    return "cuda" if torch.cuda.is_available() else "cpu"
  if value.startswith("cuda") and not torch.cuda.is_available():
    raise DeviceError("CUDA was requested but torch.cuda.is_available() is false")
  if value == "mps" and (
    platform.system() != "Darwin" or not torch.backends.mps.is_available()
  ):
    raise DeviceError("MPS was requested but is not available in this PyTorch build")
  # Upstream includes operations whose MPS coverage varies by PyTorch release.
  # Loading is allowed, but the caller must opt in and the smoke inference is
  # the explicit compatibility validation.
  if value != "cpu" and value != "mps" and not value.startswith("cuda"):
    raise DeviceError(
      f"Unsupported device {requested!r}; use cpu, cuda[:N], mps, or auto"
    )
  return value


class PhoneticXEUSRecognizer(BasePhoneRecognizer):
  def __init__(self, model: Any, snapshot: Path, device: str):
    self._model = model
    self._snapshot = snapshot
    self._device = device
    self._verified_checkpoint_sha256: str | None = None
    self._vocabulary = self._load_vocabulary(snapshot)
    self._validate_config()
    self.snapshot_configuration = self._configuration_hashes()
    started = time.perf_counter()
    self.revalidate_checkpoint()
    self._checkpoint_validation_time_sec = time.perf_counter() - started
    self._initialization_timings: dict[str, float] = {
      "checkpoint_validation_sec": self._checkpoint_validation_time_sec,
    }

  @classmethod
  def load(
    cls,
    *,
    device: str = "cpu",
    precision: str = "float32",
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    **_: Any,
  ) -> PhoneticXEUSRecognizer:
    if precision != "float32":
      raise ValueError("Phase 1 supports only the upstream FP32 baseline")
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel

    resolved_device = resolve_device(device)
    snapshot_started = time.perf_counter()
    snapshot = Path(
      snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=str(cache_dir) if cache_dir else None,
        allow_patterns=list(SNAPSHOT_PATTERNS),
        local_files_only=local_files_only,
      )
    )
    snapshot_resolution_sec = time.perf_counter() - snapshot_started
    # Loading from the immutable local snapshot is essential: the upstream
    # remote module internally resolves its vendored pxeus package from the
    # model path. A model-id load could otherwise perform an unpinned download.
    model_started = time.perf_counter()
    model = AutoModel.from_pretrained(
      snapshot,
      trust_remote_code=True,
      local_files_only=True,
      torch_dtype=torch.float32,
    )
    model.to(resolved_device, dtype=torch.float32)
    model.eval()
    model_loading_sec = time.perf_counter() - model_started
    initialization_started = time.perf_counter()
    recognizer = cls(model, snapshot, resolved_device)
    recognizer._initialization_timings.update(
      {
        "snapshot_resolution_sec": snapshot_resolution_sec,
        "model_loading_sec": model_loading_sec,
        "recognizer_initialization_sec": (time.perf_counter() - initialization_started),
      }
    )
    if resolved_device == "mps":
      try:
        recognizer.frame_logits(np.zeros(1_600, dtype=np.float32))
      except Exception as exc:
        raise DeviceError(
          "MPS is available but incompatible with the pinned model operations"
        ) from exc
    return recognizer

  @staticmethod
  def _load_vocabulary(snapshot: Path) -> tuple[str, ...]:
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    vocab_path = snapshot / config["vocab_file"]
    mapping = json.loads(vocab_path.read_text(encoding="utf-8"))
    ordered: list[str | None] = [None] * (max(mapping.values()) + 1)
    for token, index in mapping.items():
      ordered[index] = token
    if any(token is None for token in ordered):
      raise RuntimeError(f"Vocabulary has non-contiguous indices: {vocab_path}")
    return tuple(token for token in ordered if token is not None)

  @staticmethod
  def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

  def _validate_config(self) -> None:
    layers = tuple(int(value) for value in self._model.config.interctc_layer_idx)
    conditioning = bool(self._model.config.interctc_use_conditioning)
    if layers != EXPECTED_INTERCTC_LAYERS or not conditioning:
      raise RuntimeError(
        "Pinned model does not expose the corrected self-conditioned CTC config: "
        f"layers={layers}, conditioning={conditioning}"
      )

  @staticmethod
  def _validate_waveform(waveform: np.ndarray, sampling_rate: int) -> np.ndarray:
    if sampling_rate != 16_000:
      raise ValueError(f"PhoneticXEUS requires 16000 Hz, got {sampling_rate}")
    array = np.asarray(waveform, dtype=np.float32)
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
      raise ValueError("Waveform must be a nonempty, finite, one-dimensional array")
    return np.ascontiguousarray(array)

  def _configuration_hashes(self):
    return {
      "config_sha256": self._sha256(self._snapshot / "config.json"),
      "vocabulary_sha256": self._sha256(self._snapshot / self._model.config.vocab_file),
    }

  def transcribe(
    self, waveform: np.ndarray, sampling_rate: int = 16_000
  ) -> Transcription:
    import torch

    self._require_full_backbone()
    array = self._validate_waveform(waveform, sampling_rate)
    tensor = torch.from_numpy(array).to(self._device)
    with torch.inference_mode():
      result = self._model.transcribe(tensor, sampling_rate=sampling_rate)[0]
    return Transcription(
      raw_phones=result["predicted_transcript"],
      processed_ipa=result["processed_transcript"],
    )

  def frame_logits(
    self, waveform: np.ndarray, sampling_rate: int = 16_000
  ) -> np.ndarray:
    import torch

    self._require_full_backbone()
    array = self._validate_waveform(waveform, sampling_rate)
    tensor = torch.from_numpy(array).unsqueeze(0).to(self._device)
    with torch.inference_mode():
      logits = self._model(input_values=tensor).logits
    return logits[0].detach().float().cpu().numpy()

  def ctc_diagnostic_spec(self) -> dict[str, Any]:
    """Read the decoder and valid-convolution geometry from the pinned model."""
    core = self._model.model
    blank_id = int(core.get_blank_id())
    if tuple(core.token_list) != self.vocabulary or not 0 <= blank_id < len(
      self.vocabulary
    ):
      raise RuntimeError("Upstream decoder vocabulary or blank ID is inconsistent")
    stride, receptive_field = 1, 1
    for block in core.frontend.layers:
      receptive_field += (int(block.kernel_size) - 1) * stride
      stride *= int(block.stride)
    if stride != core.points_by_frames() or not core.encoder.interctc_use_conditioning:
      raise RuntimeError("Unexpected PhoneticXEUS frontend or conditioning path")
    if core.interctc_ctc_type == "ortho" and core.ctc_aux is not None:
      raise RuntimeError("Intermediate CTC does not share the final phone vocabulary")
    return {
      "blank_id": blank_id,
      "blank_token": self.vocabulary[blank_id],
      "stride_samples": stride,
      "receptive_field_samples": receptive_field,
      "sampling_rate": 16_000,
      "frontend_normalizes_waveform": bool(core.frontend.normalize_audio),
      "waveform_layer_norm_eps": 1e-5,
      "intermediate_layers": list(EXPECTED_INTERCTC_LAYERS),
    }

  def diagnostic_ctc_logits(
    self,
    waveform: np.ndarray,
    *,
    validate_transcription: bool = False,
    target_normalization_samples: np.ndarray | None = None,
  ) -> tuple[dict[str, np.ndarray], Transcription | None]:
    """Observe the shared CTC head during one ordinary conditioned forward."""
    import torch

    array = self._validate_waveform(waveform, 16_000)
    core = self._model.model
    captured: list[Any] = []
    handles = []

    def collect(_module: Any, _inputs: Any, output: Any) -> None:
      captured.append(output.detach())

    # The pinned CTC.softmax calls ctc_lo at 4/8/12, before each update.
    # The last call is the ordinary final projection, shared by both paths.
    handles.append(core.ctc.ctc_lo.register_forward_hook(collect))
    try:
      if target_normalization_samples is not None:
        if not core.frontend.normalize_audio or validate_transcription:
          raise ValueError("Target-statistics control requires upstream LayerNorm")
        target = self._validate_waveform(target_normalization_samples, 16_000)
        raw = torch.from_numpy(array).to(self._device)
        target_tensor = torch.from_numpy(target).to(self._device)
        with torch.inference_mode():
          variance, mean = torch.var_mean(target_tensor, correction=0)
          normalized = (raw - mean) * torch.rsqrt(variance + 1e-5)

        def replace_normalized_waveform(_module: Any, inputs: Any) -> tuple:
          if inputs[0].shape != (1, 1, array.size):
            raise RuntimeError("Unexpected input to the pinned first CNN block")
          return (normalized.reshape(1, 1, -1), *inputs[1:])

        handles.append(
          core.frontend.layers[0].register_forward_pre_hook(replace_normalized_waveform)
        )
      if validate_transcription:
        upstream = self.transcribe(array)
        final = None
      else:
        upstream = None
        final = self.frame_logits(array)
    finally:
      for handle in handles:
        handle.remove()
    names = [str(layer) for layer in EXPECTED_INTERCTC_LAYERS] + ["final"]
    if len(captured) != len(names):
      raise RuntimeError(f"Expected four shared CTC calls, got {len(captured)}")
    result = {
      name: (
        final
        if name == "final" and final is not None
        else value[0].float().cpu().numpy()
      )
      for name, value in zip(names, captured, strict=True)
    }
    return result, upstream

  @property
  def verified_checkpoint_sha256(self) -> str:
    """Return the identity retained by a successful integrity validation."""
    if self._verified_checkpoint_sha256 is None:
      raise RuntimeError("Checkpoint integrity has not been successfully verified")
    return self._verified_checkpoint_sha256

  @property
  def initialization_timings(self) -> dict[str, float]:
    return dict(self._initialization_timings)

  def verify_checkpoint(self) -> str:
    """Verify once per recognizer and reuse the retained checkpoint identity."""
    if self._verified_checkpoint_sha256 is None:
      return self.revalidate_checkpoint()
    return self._verified_checkpoint_sha256

  def revalidate_checkpoint(self) -> str:
    """Force a fresh checkpoint read and SHA-256 integrity validation."""
    from src.config import file_sha256

    self._verified_checkpoint_sha256 = None
    if hasattr(self, "snapshot_configuration") and (
      self._configuration_hashes() != self.snapshot_configuration
    ):
      raise RuntimeError("Pinned snapshot configuration or vocabulary changed")
    actual = file_sha256(self._snapshot / "model.safetensors")
    if actual != CHECKPOINT_SHA256:
      raise RuntimeError("Loaded checkpoint bytes differ from the pinned SHA-256")
    self._verified_checkpoint_sha256 = actual
    return actual

  def phase3_ctc_output(
    self,
    waveform: np.ndarray,
    sampling_rate: int = 16_000,
    *,
    representations: tuple[str, ...] = ("frontend", "4", "8", "12", "final"),
    heads: tuple[str, ...] = ("4", "8", "12", "final"),
    original_sample_rate: int | None = None,
    original_duration_sec: float | None = None,
  ):
    """Expose aligned hidden states and shared CTC calls from one forward pass.

    Hooks observe the ordinary upstream computation and never replace the
    intermediate probabilities used for self-conditioning. This is a Phase 3
    post-hoc interface; the original baseline methods remain unchanged.
    """
    import torch

    from src.phase3.types import CTCOutput

    self._require_full_backbone()
    array = self._validate_waveform(waveform, sampling_rate)
    original_rate = (
      sampling_rate if original_sample_rate is None else original_sample_rate
    )
    duration = (
      len(array) / sampling_rate
      if original_duration_sec is None
      else original_duration_sec
    )
    if original_rate <= 0 or not np.isfinite(duration) or duration <= 0:
      raise ValueError("Invalid original audio sample rate or duration")
    core = self._model.model
    requested_representations = tuple(dict.fromkeys(representations))
    requested_heads = tuple(dict.fromkeys(heads))
    allowed = {"frontend", "4", "8", "12", "final"}
    if not set(requested_representations) <= allowed:
      raise ValueError("Unknown Phase 3 representation requested")
    if not requested_heads or not set(requested_heads) <= {"4", "8", "12", "final"}:
      raise ValueError("Unknown Phase 3 CTC head requested")
    spec = self.ctc_diagnostic_spec()
    field, stride = spec["receptive_field_samples"], spec["stride_samples"]
    # No receptive field is valid for sub-kernel audio. Run the minimum
    # safe convolution length to obtain dimensions, then discard its frame.
    samples = np.pad(array, (0, max(0, field - len(array))))
    frames = max(0, 1 + (len(array) - field) // stride)
    names = tuple(str(layer) for layer in EXPECTED_INTERCTC_LAYERS) + ("final",)
    expected = (1, max(1, frames), len(self.vocabulary))
    hidden: dict[str, torch.Tensor] = {}
    projected: dict[str, torch.Tensor] = {}
    calls = 0
    handles = []

    def tensor_from(value: Any) -> torch.Tensor:
      while isinstance(value, (tuple, list)):
        value = value[0]
      if not isinstance(value, torch.Tensor):
        raise TypeError(f"Hook did not receive a tensor: {type(value).__name__}")
      return value

    def capture_hidden(name: str):
      def hook(_module: Any, _inputs: Any, output: Any) -> None:
        hidden[name] = tensor_from(output).detach()

      return hook

    def capture_logits(_module: Any, _inputs: Any, output: Any) -> None:
      nonlocal calls
      value = tensor_from(output)
      if calls >= len(names) or tuple(value.shape) != expected:
        raise RuntimeError(f"Unexpected CTC projection {calls + 1}: {value.shape}")
      name = names[calls]
      calls += 1
      if name in requested_heads or name == "final":
        projected[name] = value.detach()

    if "frontend" in requested_representations:
      handles.append(core.frontend.register_forward_hook(capture_hidden("frontend")))
    for layer in EXPECTED_INTERCTC_LAYERS:
      name = str(layer)
      if name in requested_representations:
        handles.append(
          core.encoder.encoders[layer - 1].register_forward_hook(capture_hidden(name))
        )
    if "final" in requested_representations:
      handles.append(
        core.encoder.after_norm.register_forward_hook(capture_hidden("final"))
      )
    handles.append(core.ctc.ctc_lo.register_forward_hook(capture_logits))
    tensor = torch.from_numpy(samples).unsqueeze(0).to(self._device)
    try:
      with torch.inference_mode():
        model_output = self._model(input_values=tensor)
    finally:
      for handle in handles:
        handle.remove()
    if calls != len(names):
      raise RuntimeError(f"Expected four shared CTC projections, got {calls}")
    final_logits = model_output.logits.detach()
    if not torch.equal(projected["final"], final_logits):
      raise RuntimeError("Hooked final CTC logits differ from the model output")
    if set(hidden) != set(requested_representations):
      raise RuntimeError("One or more requested representation hooks did not fire")
    selected_logits = {
      name: projected[name][0, :frames].float().cpu().numpy()
      for name in requested_heads
    }
    selected_hidden = {
      name: value[0, :frames].float().cpu().numpy() for name, value in hidden.items()
    }
    for name, value in hidden.items():
      if value.ndim != 3 or tuple(value.shape[:2]) != expected[:2]:
        raise RuntimeError(
          f"Representation {name!r} is not CTC-frame aligned: {value.shape}"
        )
    timestamps = (
      np.arange(frames, dtype=np.float64) * spec["stride_samples"]
      + spec["receptive_field_samples"] / 2
    ) / sampling_rate
    output = CTCOutput(
      logits=selected_logits,
      representations=selected_hidden,
      valid_mask=np.ones(frames, dtype=np.bool_),
      frame_timestamps_sec=timestamps,
      vocabulary=self.vocabulary,
      blank_id=spec["blank_id"],
      blank_token=spec["blank_token"],
      sample_rate=sampling_rate,
      duration_sec=len(array) / sampling_rate,
      stride_samples=spec["stride_samples"],
      receptive_field_samples=spec["receptive_field_samples"],
      metadata={
        "single_backbone_forward": True,
        "interctc_conditioning_preserved": True,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "original_sample_rate": original_rate,
        "original_duration_sec": duration,
        "model_input_samples": len(array),
        "requested_heads": list(requested_heads),
        "requested_representations": list(requested_representations),
      },
    )
    return output.validate()

  def phase3_ctc_batch(
    self,
    waveforms: np.ndarray,
    attention_mask: np.ndarray,
    sampling_rate: int = 16_000,
    **options: Any,
  ):
    """Apply right-padding masks before per-waveform upstream normalization."""
    values = np.asarray(waveforms)
    mask = np.asarray(attention_mask)
    if (
      values.ndim != 2 or mask.shape != values.shape or not np.isin(mask, [0, 1]).all()
    ):
      raise ValueError(
        "Expected aligned [utterance, sample] waveforms and binary masks"
      )
    lengths = mask.sum(axis=1)
    if not (lengths > 0).all() or not np.array_equal(
      mask, np.arange(values.shape[1]) < lengths[:, None]
    ):
      raise ValueError("Only nonempty, right-padded waveforms are supported")
    # Trim each item before upstream waveform normalization.
    return tuple(
      self.phase3_ctc_output(waveform[: int(length)], sampling_rate, **options)
      for waveform, length in zip(values, lengths, strict=True)
    )

  def truncated_output(
    self,
    waveform: np.ndarray,
    sampling_rate: int = 16_000,
    *,
    layer: int = 12,
  ):
    """Run a validated fixed intermediate exit for Phase 4 deployment adapters."""
    from src.efficiency.truncation import truncate_backbone

    return truncate_backbone(self, waveform, layer=layer, sampling_rate=sampling_rate)

  def _require_full_backbone(self):
    if getattr(self, "_fixed_only", False):
      raise RuntimeError("This recognizer has encoder blocks relocated to CPU")

  def extract_representations(
    self,
    waveform: np.ndarray,
    sampling_rate: int = 16_000,
    *,
    layers: tuple[str, ...] = ("interctc:4", "interctc:8", "interctc:12", "final"),
  ) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, Any]]:
    """Observe the ordinary conditioned forward path with temporary hooks.

    Encoder layer labels are one-based, matching upstream's
    ``layer_idx + 1`` convention. Hooks do not switch to ``return_all_hs``
    because that upstream mode bypasses intermediate CTC conditioning.
    """
    import torch

    self._require_full_backbone()
    array = self._validate_waveform(waveform, sampling_rate)
    core = self._model.model
    encoder_blocks = core.encoder.encoders
    requested = tuple(dict.fromkeys(layers))
    captured: dict[str, torch.Tensor] = {}
    handles = []

    def tensor_from(value: Any) -> torch.Tensor:
      while isinstance(value, (tuple, list)):
        value = value[0]
      if not isinstance(value, torch.Tensor):
        raise TypeError(f"Hook did not receive a tensor: {type(value).__name__}")
      return value

    def capture(name: str):
      def hook(_module: Any, _inputs: Any, output: Any) -> None:
        captured[name] = tensor_from(output).detach()

      return hook

    aliases: dict[str, str] = {}
    for label in requested:
      if label == "frontend":
        handles.append(core.frontend.register_forward_hook(capture(label)))
      elif label in {"preencoder", "input_acoustic"}:
        handles.append(core.preencoder.register_forward_hook(capture(label)))
      elif label in {"final", "pre_ctc"}:
        handles.append(core.encoder.after_norm.register_forward_hook(capture(label)))
      elif label.startswith(("encoder:", "interctc:")):
        number = int(label.split(":", 1)[1])
        if number < 1 or number > len(encoder_blocks):
          raise ValueError(
            f"Encoder layer {number} is outside 1..{len(encoder_blocks)}"
          )
        handles.append(encoder_blocks[number - 1].register_forward_hook(capture(label)))
        if label.startswith("interctc:") and number not in EXPECTED_INTERCTC_LAYERS:
          raise ValueError(f"Layer {number} is not an intermediate CTC layer")
        aliases[label] = f"encoder:{number}:pre_conditioning"
      else:
        raise ValueError(f"Unknown representation layer {label!r}")
    tensor = torch.from_numpy(array).unsqueeze(0).to(self._device)
    try:
      with torch.inference_mode():
        logits = self._model(input_values=tensor).logits
    finally:
      for handle in handles:
        handle.remove()
    missing = sorted(set(requested) - captured.keys())
    if missing:
      raise RuntimeError(f"Representation hooks did not fire: {missing}")
    representations = {
      name: value[0].detach().float().cpu().numpy() for name, value in captured.items()
    }
    frame_count = next(iter(representations.values())).shape[0]
    stride_samples = int(core.points_by_frames())
    receptive_field_samples = 1
    accumulated_stride = 1
    for block in core.frontend.layers:
      receptive_field_samples += (int(block.kernel_size) - 1) * accumulated_stride
      accumulated_stride *= int(block.stride)
    frame_centers = (
      receptive_field_samples / 2
      + np.arange(frame_count, dtype=np.float64) * stride_samples
    ) / sampling_rate
    metadata = {
      "layer_identity": {name: aliases.get(name, name) for name in requested},
      "dimensions": {
        name: list(value.shape) for name, value in representations.items()
      },
      "frame_count": frame_count,
      "frame_stride_samples": stride_samples,
      "frame_stride_seconds": stride_samples / sampling_rate,
      "receptive_field_samples": receptive_field_samples,
      "receptive_field_seconds": receptive_field_samples / sampling_rate,
      "frame_timestamp_definition": "center_of_frontend_receptive_field",
      "frame_timestamps_seconds": frame_centers.tolist(),
      "valid_frames": frame_count,
      "validity_mask": [True] * frame_count,
      "one_based_encoder_indexing": True,
      "interctc_conditioning_preserved": True,
      "model_checkpoint_sha256": self.metadata.checkpoint_sha256,
    }
    return representations, logits[0].detach().float().cpu().numpy(), metadata

  @property
  def vocabulary(self) -> tuple[str, ...]:
    return self._vocabulary

  def parameter_counts(self) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in self._model.parameters())
    trainable = sum(
      parameter.numel()
      for parameter in self._model.parameters()
      if parameter.requires_grad
    )
    return total, trainable

  @property
  def metadata(self) -> ModelMetadata:
    total, trainable = self.parameter_counts()
    return ModelMetadata(
      model_id=MODEL_ID,
      revision=MODEL_REVISION,
      upstream_source_revision=UPSTREAM_SOURCE_REVISION,
      sampling_rate=16_000,
      precision="float32",
      device=self._device,
      interctc_layers=EXPECTED_INTERCTC_LAYERS,
      interctc_conditioning=True,
      parameter_count=total,
      trainable_parameter_count=trainable,
      vocabulary_size=len(self.vocabulary),
      snapshot_path=str(self._snapshot),
      checkpoint_sha256=self.verified_checkpoint_sha256,
      config_sha256=self._sha256(self._snapshot / "config.json"),
      vocabulary_sha256=self._sha256(self._snapshot / self._model.config.vocab_file),
    )


def recognizer_from_config(config: dict[str, Any]) -> PhoneticXEUSRecognizer:
  model_config = config["model"]
  if model_config.get("id", MODEL_ID) != MODEL_ID:
    raise ValueError("Phase 1 config may only select changelinglab/PhoneticXeus")
  if model_config.get("revision", MODEL_REVISION) != MODEL_REVISION:
    raise ValueError(f"Phase 1 requires pinned model revision {MODEL_REVISION}")
  return PhoneticXEUSRecognizer.load(
    device=config["device"].get("type", "cpu"),
    precision=config["precision"].get("dtype", "float32"),
    local_files_only=bool(model_config.get("local_files_only", False)),
  )
