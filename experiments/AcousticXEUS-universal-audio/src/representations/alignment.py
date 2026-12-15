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
  "align_to_grid",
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


def align_to_grid(
  values: np.ndarray,
  source_timestamps: np.ndarray,
  source_valid: np.ndarray,
  target_timestamps: np.ndarray,
  target_valid: np.ndarray,
  *,
  maximum_distance: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """Nearest-frame alignment that never interpolates through invalid frames."""
  matrix = np.asarray(values)
  source = np.asarray(source_timestamps, dtype=float)
  source_mask = np.asarray(source_valid, dtype=bool)
  target = np.asarray(target_timestamps, dtype=float)
  target_mask = np.asarray(target_valid, dtype=bool).copy()
  if (
    matrix.ndim != 2
    or matrix.shape[0] != len(source)
    or source.shape != source_mask.shape
    or target.shape != target_mask.shape
    or not np.isfinite(source).all()
    or not np.isfinite(target).all()
    or (len(source) > 1 and not np.all(np.diff(source) > 0))
    or (len(target) > 1 and not np.all(np.diff(target) > 0))
  ):
    raise ValueError("Invalid representation alignment inputs")
  if maximum_distance is None:
    strides = np.diff(source)
    maximum_distance = float(np.median(strides) / 2 + 1e-8) if len(strides) else 1e-8
  if maximum_distance < 0 or not np.isfinite(maximum_distance):
    raise ValueError("Alignment distance must be finite and nonnegative")
  output = np.zeros((len(target), matrix.shape[1]), dtype=matrix.dtype)
  if not len(source):
    return output, np.zeros(len(target), dtype=bool)
  right = np.searchsorted(source, target, side="left")
  left = np.clip(right - 1, 0, len(source) - 1)
  right = np.clip(right, 0, len(source) - 1)
  choose_right = (~source_mask[left] & source_mask[right]) | (
    (source_mask[left] == source_mask[right])
    & (np.abs(source[right] - target) < np.abs(source[left] - target))
  )
  nearest = np.where(choose_right, right, left)
  accepted = (
    target_mask
    & source_mask[nearest]
    & (np.abs(source[nearest] - target) <= maximum_distance)
  )
  output[accepted] = matrix[nearest[accepted]]
  return output, accepted
