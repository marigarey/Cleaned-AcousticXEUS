"""Training-only speaker/global acoustic normalization with missing-value masks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class NormalizationStats:
  mean: dict[str, list[float]]
  scale: dict[str, list[float]]
  fitted_partition: str
  fitted_speakers: tuple[str, ...]
  group_field: str | None = None
  group_mean: dict[str, dict[str, list[float]]] | None = None
  group_scale: dict[str, dict[str, list[float]]] | None = None


def fit_normalization(
  rows: list[dict[str, Any]],
  feature_names: list[str],
  *,
  partition: str,
  group_field: str | None = "speaker_id",
) -> NormalizationStats:
  if partition in {"test", "evaluation", "final_evaluation"}:
    raise ValueError("Normalization statistics may not be fitted on evaluation data")
  if not rows or any(row.get("partition") != partition for row in rows):
    raise ValueError("All normalization rows must belong to the declared fit partition")
  mean, scale = {}, {}
  for name in feature_names:
    values = np.asarray([row[name] for row in rows], dtype=np.float64)
    mean[name] = np.nanmean(values, axis=0).reshape(-1).tolist()
    standard = np.nanstd(values, axis=0)
    standard = np.where(standard > 1e-12, standard, 1.0)
    scale[name] = standard.reshape(-1).tolist()
  speakers = tuple(
    sorted(
      {str(row["speaker_id"]) for row in rows if row.get("speaker_id") is not None}
    )
  )
  group_mean: dict[str, dict[str, list[float]]] = {}
  group_scale: dict[str, dict[str, list[float]]] = {}
  if group_field is not None:
    groups = sorted({str(row[group_field]) for row in rows if row.get(group_field)})
    for group in groups:
      selected = [row for row in rows if str(row.get(group_field)) == group]
      group_mean[group], group_scale[group] = {}, {}
      for name in feature_names:
        values = np.asarray([row[name] for row in selected], dtype=np.float64)
        group_mean[group][name] = np.nanmean(values, axis=0).reshape(-1).tolist()
        standard = np.nanstd(values, axis=0)
        standard = np.where(standard > 1e-12, standard, 1.0)
        group_scale[group][name] = standard.reshape(-1).tolist()
  return NormalizationStats(
    mean,
    scale,
    partition,
    speakers,
    group_field,
    group_mean,
    group_scale,
  )


def normalize_features(
  values: dict[str, np.ndarray],
  stats: NormalizationStats,
  *,
  group: str | None = None,
) -> dict[str, np.ndarray]:
  result = {}
  for name, array in values.items():
    if name not in stats.mean:
      result[name] = np.asarray(array).copy()
      continue
    use_group = (
      group is not None
      and stats.group_mean is not None
      and stats.group_scale is not None
      and group in stats.group_mean
      and name in stats.group_mean[group]
    )
    mean = stats.group_mean[group][name] if use_group else stats.mean[name]
    scale = stats.group_scale[group][name] if use_group else stats.scale[name]
    shape = np.asarray(array).shape[1:] or ()
    result[name] = (np.asarray(array) - np.asarray(mean).reshape(shape)) / np.asarray(
      scale
    ).reshape(shape)
  return result
