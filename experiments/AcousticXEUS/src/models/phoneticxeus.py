"""Pinned, unmodified Hugging Face PhoneticXEUS integration."""

from __future__ import annotations

import hashlib
import json
import platform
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
    self._vocabulary = self._load_vocabulary(snapshot)
    self._validate_config()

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
    snapshot = Path(
      snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        cache_dir=str(cache_dir) if cache_dir else None,
        allow_patterns=list(SNAPSHOT_PATTERNS),
        local_files_only=local_files_only,
      )
    )
    # Loading from the immutable local snapshot is essential: the upstream
    # remote module internally resolves its vendored pxeus package from the
    # model path. A model-id load could otherwise perform an unpinned download.
    model = AutoModel.from_pretrained(
      snapshot,
      trust_remote_code=True,
      local_files_only=True,
      torch_dtype=torch.float32,
    )
    model.to(resolved_device, dtype=torch.float32)
    model.eval()
    recognizer = cls(model, snapshot, resolved_device)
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

  def transcribe(
    self, waveform: np.ndarray, sampling_rate: int = 16_000
  ) -> Transcription:
    import torch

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

  def verify_checkpoint(self) -> str:
    from src.config import file_sha256

    actual = file_sha256(self._snapshot / "model.safetensors")
    if actual != CHECKPOINT_SHA256:
      raise RuntimeError("Loaded checkpoint bytes differ from the pinned SHA-256")
    return actual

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
      checkpoint_sha256=CHECKPOINT_SHA256,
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
