"""Fixed layer-12 execution and validation receipts for deployment."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

from src.artifacts import sha256_json
from src.config import file_sha256
from src.efficiency.truncation import (
  executed_parameter_count,
  truncate_backbone,
  validate_truncation_architecture,
)
from src.models.phoneticxeus import MODEL_REVISION
from src.phase3.types import CTCOutput
from src.phase3b.model import Phase3BModel

EXIT_LAYER = 12
VALIDATION_SCHEMA = "acousticxeus-b2-equivalence-v1"


def fixed_compatibility(context, model):
  if context.get("kind") != "phase3b" or type(model) is not Phase3BModel:
    return "Only a Phase 3B neural replacement head is supported"
  if tuple(model.input_dims) != ("12",):
    return "The head requires representations other than layer 12"
  if model.head_strategy != "replacement" or context.get("a7"):
    return "The head requires or declares pretrained posterior inputs"
  return None


def validation_identity(runner):
  root = Path(__file__).parents[1]
  files = (
    "inference/execution.py",
    "inference/deployment.py",
    "inference/validate_b2.py",
    "efficiency/truncation.py",
    "models/phoneticxeus.py",
    "phase3c/inference.py",
    "phase3b/model.py",
    "phase3/representation_fusion.py",
    "phase3/calibration.py",
    "phase3/decoding.py",
    "diagnostics/ctc_context.py",
    "audio/loading.py",
  )
  device = torch.device(runner.device)
  return {
    "bundle_sha256": runner.fingerprint,
    "checkpoint_sha256": runner.checkpoint,
    "snapshot_configuration": getattr(runner.recognizer, "snapshot_configuration", {}),
    "model_revision": MODEL_REVISION,
    "device_type": device.type,
    "system": platform.system(),
    "machine": platform.machine(),
    "cuda_device": torch.cuda.get_device_name(device)
    if device.type == "cuda"
    else None,
    "cuda_version": torch.version.cuda if device.type == "cuda" else None,
    "torch": str(torch.__version__),
    "float32_matmul_precision": torch.get_float32_matmul_precision(),
    "cuda_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    "precision": "float32",
    "layer": EXIT_LAYER,
    "implementation_sha256": sha256_json(
      {name: file_sha256(root / name) for name in files}
    ),
  }


def _proof(runner, validation, *, resident=False):
  raw = Path(validation).read_bytes()
  receipt = json.loads(raw)
  if (
    receipt.get("schema") != VALIDATION_SCHEMA
    or receipt.get("validated") is not True
    or receipt.get("identity") != validation_identity(runner)
    or receipt.get("resident_model_reduction", False) != resident
    or receipt.get("historical_cases", 0) < 1
    or receipt.get("chunked_cases", 0) < 2
  ):
    raise ValueError(
      "Receipt does not match this execution path, bundle, runtime or code"
    )
  return {
    "sha256": hashlib.sha256(raw).hexdigest(),
    "identity": receipt["identity"],
    "historical_cases": receipt["historical_cases"],
    "chunked_cases": receipt["chunked_cases"],
  }


def resolve_execution(runner, mode, exit_layer, validation, validation_run):
  if mode not in {"full", "fixed", "auto"}:
    raise ValueError(f"Unknown execution mode: {mode}")
  requested_layer = exit_layer
  if mode == "fixed" and exit_layer is None:
    requested_layer = EXIT_LAYER
  if exit_layer is not None and (mode != "fixed" or exit_layer != EXIT_LAYER):
    raise ValueError("--exit-layer 12 requires fixed execution")
  reason = None
  proof = None
  fixed = False
  if mode != "full":
    reason = fixed_compatibility(runner.context, runner.model)
    if reason is None and (
      not runner.context.get("checkpoint_sha256")
      or torch.device(runner.device).type not in {"cpu", "cuda"}
    ):
      reason = "Fixed execution requires a pinned backbone and CPU or CUDA"
    if reason is None:
      try:
        validate_truncation_architecture(runner.recognizer, EXIT_LAYER)
      except (AttributeError, RuntimeError, ValueError) as exc:
        reason = str(exc)
    if reason is None and not validation_run:
      if validation is None:
        reason = "A passing end-to-end equivalence receipt is required"
      else:
        try:
          proof = _proof(runner, validation)
        except (OSError, ValueError, KeyError, AttributeError) as exc:
          reason = f"Invalid end-to-end equivalence receipt: {exc}"
    fixed = reason is None
    if mode == "fixed" and not fixed:
      raise ValueError(f"Fixed execution rejected: {reason}")

  core = getattr(runner.recognizer._model, "model", None)
  blocks = getattr(getattr(core, "encoder", None), "encoders", ())
  backbone = sum(p.numel() for p in runner.recognizer._model.parameters())
  head = sum(p.numel() for p in runner.model.parameters()) if runner.model else 0
  counts = (
    executed_parameter_count(runner.recognizer, EXIT_LAYER, project_exit=False)
    if fixed
    else None
  )
  return {
    "requested_mode": mode,
    "effective_mode": "fixed" if fixed else "full",
    "requested_exit_layer": requested_layer,
    "executed_encoder_layers": list(
      range(1, (EXIT_LAYER if fixed else len(blocks)) + 1)
    ),
    "resident_parameters": backbone + head,
    "executed_parameters": (
      counts["truncated_executed_parameters"] if counts else backbone
    )
    + head,
    "backbone_resident_parameters": backbone,
    "trained_head_parameters": head,
    "checkpoint_validation": "verified",
    "fallback_reason": reason,
    "equivalence_validation": proof,
  }


def configure_residency(runner, requested, validation, validation_run, *, shared):
  """Optionally hold unused encoder blocks on CPU with a separate CUDA receipt."""
  metadata = {
    "requested": requested,
    "effective": False,
    "fallback_reason": None,
    "equivalence_validation": None,
  }
  if not requested:
    return metadata
  if runner.execution["effective_mode"] != "fixed":
    metadata["fallback_reason"] = "Resident reduction requires fixed execution"
    return metadata
  if shared or torch.device(runner.device).type != "cuda":
    metadata["fallback_reason"] = (
      "Resident reduction requires a dedicated CUDA recognizer"
    )
    return metadata
  if not validation_run:
    try:
      if not validation:
        raise ValueError("A separate resident-model equivalence receipt is required")
      metadata["equivalence_validation"] = _proof(runner, validation, resident=True)
    except (OSError, ValueError, KeyError, AttributeError) as exc:
      metadata["fallback_reason"] = str(exc)
      return metadata
  encoder = runner.recognizer._model.model.encoder
  for module in (*encoder.encoders[EXIT_LAYER:], encoder.after_norm):
    if module is not None:
      module.cpu()
  with torch.cuda.device(runner.device):
    torch.cuda.empty_cache()
  runner.recognizer._fixed_only = True
  resident = sum(
    parameter.numel()
    for model in (runner.recognizer._model, runner.model)
    for parameter in model.parameters()
    if parameter.is_cuda
  )
  runner.execution["resident_parameters"] = resident
  runner.execution["backbone_resident_parameters"] = (
    resident - runner.execution["trained_head_parameters"]
  )
  metadata["effective"] = True
  return metadata


def observe_fixed(recognizer, samples, *, representations, heads):
  if tuple(representations) != ("12",) or heads:
    raise ValueError("Fixed execution supplies only the layer-12 representation")
  result = truncate_backbone(recognizer, samples, layer=EXIT_LAYER, project_exit=False)
  spec = recognizer.ctc_diagnostic_spec()
  times = result.frame_timestamps_sec
  return CTCOutput(
    logits={},
    representations={"12": result.representation},
    valid_mask=np.ones(len(times), dtype=bool),
    frame_timestamps_sec=times,
    vocabulary=tuple(recognizer.vocabulary),
    blank_id=spec["blank_id"],
    blank_token=recognizer.vocabulary[spec["blank_id"]],
    sample_rate=16000,
    duration_sec=len(samples) / 16000,
    stride_samples=result.metadata["stride_samples"],
    receptive_field_samples=result.metadata["receptive_field_samples"],
    metadata={**result.metadata, "executed_layers": result.executed_layers},
  ).validate()
