"""Alignment and pooling between acoustic, annotation, and XEUS frame grids."""

import numpy as np

from src.diagnostics.acoustic_alignment import (
  PhoneInterval,
  align_by_overlap,
  frame_interval_membership,
  pool_phone_intervals,
  validate_intervals,
)

__all__ = [
  "PhoneInterval",
  "align_by_overlap",
  "frame_interval_membership",
  "pool_phone_intervals",
  "validate_intervals",
  "layer_grid",
]


def layer_grid(metadata: dict, layer: str, length: int, duration: float) -> tuple:
  """Validate a layer-specific grid or the pinned model's declared shared grid."""
  grids = metadata.get("layer_grids")
  grid = grids[layer] if grids is not None else metadata
  centers = np.asarray(grid["frame_timestamps_seconds"], dtype=float)
  valid = np.asarray(grid["validity_mask"], dtype=bool)
  stride = float(grid["frame_stride_seconds"])
  width = float(grid["receptive_field_seconds"])
  if not (
    centers.shape == valid.shape == (length,)
    and np.isfinite(centers).all()
    and 0 < stride < float("inf")
    and 0 < width < float("inf")
    and np.allclose(np.diff(centers), stride, rtol=1e-5, atol=1e-8)
  ):
    raise ValueError(
      f"{layer}: inconsistent frame centers, stride, receptive field or mask"
    )
  # Resampling rounds the input length up to a model sample. Mask actual padding.
  tolerance = 1 / 16_000 + 1e-9
  valid &= (centers - width / 2 >= -tolerance) & (
    centers + width / 2 <= duration + tolerance
  )
  return centers, valid, stride, width
