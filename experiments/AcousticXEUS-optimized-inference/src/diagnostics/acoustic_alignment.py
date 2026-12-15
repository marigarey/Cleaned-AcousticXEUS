"""Align acoustic grids to source phone intervals without equal-stride assumptions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PhoneInterval:
  phone: str
  start_sec: float
  end_sec: float


def validate_intervals(intervals: list[PhoneInterval], duration: float) -> None:
  previous = 0.0
  for interval in intervals:
    if (
      not interval.phone
      or interval.start_sec < previous
      or interval.end_sec <= interval.start_sec
      or interval.end_sec > duration + 1e-9
    ):
      raise ValueError(f"Invalid or overlapping phone interval: {interval}")
    previous = interval.end_sec


def frame_interval_membership(
  frame_centers: np.ndarray, intervals: list[PhoneInterval], duration: float
) -> np.ndarray:
  centers = np.asarray(frame_centers, dtype=np.float64)
  if (
    centers.ndim != 1 or not np.isfinite(centers).all() or np.any(np.diff(centers) <= 0)
  ):
    raise ValueError("Frame centers must be finite, one-dimensional, and increasing")
  validate_intervals(intervals, duration)
  owners = np.full(len(centers), -1, dtype=np.int64)
  for index, interval in enumerate(intervals):
    mask = (centers >= interval.start_sec) & (centers < interval.end_sec)
    owners[mask] = index
  return owners


def pool_phone_intervals(
  features: dict[str, np.ndarray],
  frame_centers: np.ndarray,
  intervals: list[PhoneInterval],
  duration: float,
) -> list[dict[str, Any]]:
  owners = frame_interval_membership(frame_centers, intervals, duration)
  rows = []
  for index, interval in enumerate(intervals):
    selected = owners == index
    row: dict[str, Any] = {
      "phone": interval.phone,
      "start_sec": interval.start_sec,
      "end_sec": interval.end_sec,
      "duration_sec": interval.end_sec - interval.start_sec,
      "frames": int(selected.sum()),
    }
    for name, values in features.items():
      array = np.asarray(values)
      if array.ndim not in {1, 2} or len(array) != len(frame_centers):
        continue
      chosen = array[selected]
      row[f"{name}_mean"] = np.nanmean(chosen, axis=0).tolist() if len(chosen) else None
      row[f"{name}_std"] = np.nanstd(chosen, axis=0).tolist() if len(chosen) else None
      row[f"{name}_valid_frames"] = (
        int(np.isfinite(chosen).all(axis=-1).sum()) if len(chosen) else 0
      )
    rows.append(row)
  return rows


def align_by_overlap(
  source_centers: np.ndarray,
  target_centers: np.ndarray,
  source_values: np.ndarray,
) -> np.ndarray:
  """Nearest-center mapping for validated grids; no equal-resolution assumption."""
  source_centers = np.asarray(source_centers)
  target_centers = np.asarray(target_centers)
  if not len(source_centers):
    return np.full((len(target_centers), *np.asarray(source_values).shape[1:]), np.nan)
  indices = np.searchsorted(source_centers, target_centers)
  indices = np.clip(indices, 0, len(source_centers) - 1)
  left = np.maximum(indices - 1, 0)
  choose_left = np.abs(target_centers - source_centers[left]) <= np.abs(
    target_centers - source_centers[indices]
  )
  indices[choose_left] = left[choose_left]
  return np.asarray(source_values)[indices]
