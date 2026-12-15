"""Conservative frame targets for Phase 3B auxiliary supervision."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from src.probes.targets import phonetic_targets

ARTICULATORY_PROPERTIES = (
  "phone_type",
  "manner",
  "place",
  "voicing",
  "nasality",
  "aspiration",
  "vowel_height",
  "vowel_backness",
  "vowel_rounding",
)


@dataclass(frozen=True)
class ArticulatorySchema:
  classes: dict[str, tuple[str, ...]]

  @classmethod
  def from_phones(cls, phones: Iterable[str]) -> ArticulatorySchema:
    values = {name: set() for name in ARTICULATORY_PROPERTIES}
    for phone in phones:
      features = phonetic_targets(phone)
      if not features.get("supported"):
        continue
      features = {
        **features,
        "phone_type": "vowel" if features.get("manner") == "vowel" else "consonant",
      }
      for name in values:
        value = features.get(name)
        if value not in {None, "", "unknown"}:
          values[name].add(str(value))
    return cls({name: tuple(sorted(items)) for name, items in values.items() if items})

  def to_dict(self) -> dict[str, list[str]]:
    return {name: list(values) for name, values in self.classes.items()}

  @classmethod
  def from_dict(cls, value: dict[str, list[str]]) -> ArticulatorySchema:
    return cls({name: tuple(items) for name, items in value.items()})


def construct_frame_targets(
  timestamps: np.ndarray,
  intervals: list[dict],
  schema: ArticulatorySchema,
  *,
  boundary_tolerance_sec: float = 0.02,
  soft_boundaries: bool = False,
) -> dict[str, np.ndarray]:
  """Create masked targets without treating missing properties as negatives."""
  centers = np.asarray(timestamps, dtype=np.float64)
  if centers.ndim != 1 or not np.isfinite(centers).all():
    raise ValueError("Frame timestamps must be a finite vector")
  if boundary_tolerance_sec <= 0:
    raise ValueError("Boundary tolerance must be positive")
  result = {
    f"articulatory__{name}": np.full(len(centers), -100, dtype=np.int64)
    for name in schema.classes
  }
  owners = np.full(len(centers), -1, dtype=np.int64)
  ambiguous = np.zeros(len(centers), dtype=bool)
  known = []
  for index, interval in enumerate(intervals):
    start = float(interval["start_sec"])
    end = float(interval["end_sec"])
    if not np.isfinite([start, end]).all() or not 0 <= start < end:
      raise ValueError("Invalid phone interval")
    inside = (centers >= start) & (centers < end)
    ambiguous |= inside & (owners >= 0)
    if interval.get("kind", "known") == "known" and interval.get("phone"):
      owners[inside & (owners < 0)] = index
      known.append((index, interval))
  owners[ambiguous] = -1
  for index, interval in known:
    features = phonetic_targets(interval["phone"])
    if not features.get("supported"):
      continue
    features = {
      **features,
      "phone_type": "vowel" if features.get("manner") == "vowel" else "consonant",
    }
    selected = owners == index
    for name, classes in schema.classes.items():
      value = features.get(name)
      if value in classes:
        result[f"articulatory__{name}"][selected] = classes.index(value)

  boundary = np.full(len(centers), np.nan, dtype=np.float32)
  boundary_distance = np.full(len(centers), np.nan, dtype=np.float32)
  # Negatives are valid only inside known phones. Crop and utterance edges are not
  # physical transitions and therefore remain negative/unknown rather than edges.
  boundary[owners >= 0] = 0
  internal = []
  ordered = sorted(known, key=lambda pair: pair[1]["start_sec"])
  for (_, left), (_, right) in zip(ordered[:-1], ordered[1:], strict=True):
    if abs(float(left["end_sec"]) - float(right["start_sec"])) <= 1e-6:
      internal.append(float(right["start_sec"]))
  for edge in internal:
    distance = np.abs(centers - edge)
    eligible_distance = owners >= 0
    boundary_distance[eligible_distance] = np.fmin(
      np.nan_to_num(boundary_distance[eligible_distance], nan=np.inf),
      distance[eligible_distance],
    )
    eligible = (owners >= 0) & (distance <= boundary_tolerance_sec)
    boundary[eligible] = (
      1 - distance[eligible] / boundary_tolerance_sec if soft_boundaries else 1
    )
  result["boundary"] = boundary
  result["boundary_distance_sec"] = boundary_distance
  result["phone_owner"] = owners
  return result


def boundary_metrics(
  probabilities: np.ndarray,
  targets: np.ndarray,
  timestamps: np.ndarray,
  *,
  threshold: float = 0.5,
  tolerances: tuple[float, ...] = (0.01, 0.02, 0.04),
  prediction_errors: np.ndarray | None = None,
) -> dict:
  valid = np.isfinite(targets)
  predicted = np.asarray(probabilities)[valid] >= threshold
  positive = np.asarray(targets)[valid] >= 0.5
  tp = int((predicted & positive).sum())
  fp = int((predicted & ~positive).sum())
  fn = int((~predicted & positive).sum())
  precision = tp / (tp + fp) if tp + fp else 0.0
  recall = tp / (tp + fn) if tp + fn else 0.0
  output = {
    "valid_frames": int(valid.sum()),
    "positive_frames": int(positive.sum()),
    "precision": precision,
    "recall": recall,
    "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
  }
  if prediction_errors is not None:
    errors = np.asarray(prediction_errors)[valid][predicted]
    errors = errors[np.isfinite(errors)].tolist()
  else:
    predicted_times = np.asarray(timestamps)[valid][predicted]
    target_times = np.asarray(timestamps)[valid][positive]
    errors = [
      float(np.min(np.abs(target_times - value)))
      for value in predicted_times
      if len(target_times)
    ]
  output["timing"] = {
    f"within_{round(tolerance * 1000)}ms": (
      sum(error <= tolerance for error in errors) / len(errors) if errors else None
    )
    for tolerance in tolerances
  }
  output["mean_absolute_error_sec"] = float(np.mean(errors)) if errors else None
  return output
