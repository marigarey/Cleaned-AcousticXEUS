"""Explicit, opt-in precision and quantization compatibility checks."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass


@dataclass(frozen=True)
class PrecisionSupport:
  mode: str
  device: str
  supported: bool
  reason: str


def check_precision(mode: str, device: str) -> PrecisionSupport:
  import torch

  if mode == "float32":
    return PrecisionSupport(mode, device, True, "reference_default")
  if mode == "float16":
    supported = device.startswith("cuda") or device == "mps"
    return PrecisionSupport(
      mode,
      device,
      supported,
      "GPU autocast" if supported else "FP16 CPU inference is not enabled",
    )
  if mode == "bfloat16":
    if device.startswith("cuda"):
      supported = torch.cuda.is_bf16_supported()
    else:
      supported = device == "cpu"
    return PrecisionSupport(
      mode,
      device,
      supported,
      "autocast support" if supported else "hardware lacks BF16 support",
    )
  if mode == "dynamic_int8":
    supported = device == "cpu"
    return PrecisionSupport(
      mode,
      device,
      supported,
      "dynamic Linear quantization" if supported else "dynamic INT8 is CPU-only",
    )
  raise ValueError(f"Unknown precision mode {mode!r}")


def autocast_context(mode: str, device: str):
  import torch

  support = check_precision(mode, device)
  if not support.supported:
    raise RuntimeError(support.reason)
  if mode in {"float32", "dynamic_int8"}:
    return nullcontext()
  device_type = "cuda" if device.startswith("cuda") else device
  dtype = torch.float16 if mode == "float16" else torch.bfloat16
  return torch.autocast(device_type=device_type, dtype=dtype)


def dynamic_int8_copy(model, device: str):
  """Return a CPU-only dynamically quantized copy; never mutate the FP32 model."""
  import copy

  import torch

  support = check_precision("dynamic_int8", device)
  if not support.supported:
    raise RuntimeError(support.reason)
  clone = copy.deepcopy(model).cpu().eval()
  return torch.ao.quantization.quantize_dynamic(
    clone, {torch.nn.Linear}, dtype=torch.qint8, inplace=False
  )
