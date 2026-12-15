"""Acoustic transition teacher for soft, reliability-aware boundary targets."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from src.phase3c.acoustic import Track


@dataclass(frozen=True)
class BoundaryTeacherConfig:
  smoothing_sec: float = 0.015
  minimum_separation_sec: float = 0.030
  peak_threshold: float = 0.35
  confidence_threshold: float = 0.25
  target_width_sec: float = 0.020
  peak_selection: bool = True
  spectral_weight: float = 1.0
  energy_weight: float = 0.8
  periodicity_weight: float = 0.7
  formant_weight: float = 0.7
  voicing_weight: float = 0.9
  onset_weight: float = 0.8

  def __post_init__(self):
    values = (
      self.smoothing_sec,
      self.minimum_separation_sec,
      self.target_width_sec,
    )
    if any(not np.isfinite(value) or value <= 0 for value in values):
      raise ValueError("Boundary teacher time settings must be finite and positive")
    if not 0 <= self.peak_threshold <= 1 or not 0 <= self.confidence_threshold <= 1:
      raise ValueError("Boundary teacher thresholds must be in [0, 1]")
    weights = (
      self.spectral_weight,
      self.energy_weight,
      self.periodicity_weight,
      self.formant_weight,
      self.voicing_weight,
      self.onset_weight,
    )
    if any(not np.isfinite(value) or value < 0 for value in weights) or not sum(
      weights
    ):
      raise ValueError("Boundary teacher requires nonnegative evidence weights")


@dataclass(frozen=True)
class BoundaryTargets:
  times: np.ndarray
  targets: np.ndarray
  reliability: np.ndarray
  evidence: np.ndarray
  events: np.ndarray
  metadata: dict


def _robust_unit(values, valid):
  result = np.zeros(len(values), dtype=np.float64)
  observed = np.abs(np.asarray(values, dtype=np.float64)[valid])
  if not len(observed):
    return result
  center = np.median(observed)
  scale = np.median(np.abs(observed - center)) * 1.4826
  scale = max(scale, np.quantile(observed, 0.75) * 0.25, 1e-8)
  result[valid] = np.clip((observed - center) / (3 * scale) + 0.25, 0, 1)
  return result


class AcousticBoundaryTeacher:
  """Combines acoustic transition evidence without asserting phone identity."""

  def __init__(self, config: BoundaryTeacherConfig | None = None):
    self.config = config or BoundaryTeacherConfig()

  @staticmethod
  def _column(track, name):
    if name not in track.names:
      return None
    index = track.names.index(name)
    return track.values[:, index], track.valid[:, index], track.reliability[:, index]

  def _evidence(self, track):
    entries = []

    def add(label, names, weight, *, transition=False):
      columns = [self._column(track, name) for name in names]
      columns = [column for column in columns if column is not None]
      if not columns or weight <= 0:
        return
      values = []
      confidences = []
      for raw, valid, reliability in columns:
        raw = np.asarray(raw, dtype=np.float64)
        if transition:
          changed = np.full(len(raw), np.nan)
          changed[1:] = np.abs(np.diff(raw))
          raw = changed
          valid = valid & np.r_[False, valid[:-1]]
          reliability = np.minimum(reliability, np.r_[0, reliability[:-1]])
        valid = valid & np.isfinite(raw)
        values.append(_robust_unit(raw, valid))
        confidences.append(np.where(valid, np.clip(reliability, 0, 1), 0))
      entries.append(
        (
          label,
          np.max(values, axis=0),
          np.max(confidences, axis=0),
          float(weight),
        )
      )

    cfg = self.config
    add("spectral", ("flux", "spectral_change"), cfg.spectral_weight)
    add("energy", ("energy_change",), cfg.energy_weight)
    add("periodicity", ("periodicity_change",), cfg.periodicity_weight)
    add(
      "formants",
      tuple(f"f{i}_{kind}" for i in range(1, 5) for kind in ("delta", "delta2")),
      cfg.formant_weight,
    )
    add("voicing", ("voicing_probability",), cfg.voicing_weight, transition=True)
    add("onset", ("onset_strength",), cfg.onset_weight)
    return entries

  def generate(self, track: Track) -> BoundaryTargets:
    if track.times.ndim != 1 or len(track.times) != len(track.values):
      raise ValueError("Boundary teacher requires a valid acoustic time grid")
    if len(track.times) > 1 and np.any(np.diff(track.times) <= 0):
      raise ValueError("Acoustic time grid must be strictly increasing")
    entries = self._evidence(track)
    count = len(track.times)
    if not entries or not count:
      zeros = np.zeros(count, dtype=np.float32)
      return BoundaryTargets(
        track.times.copy(),
        zeros.copy(),
        zeros.copy(),
        zeros.copy(),
        np.empty(0, dtype=int),
        {"config": asdict(self.config), "evidence": []},
      )
    numerator = np.zeros(count)
    support = np.zeros(count)
    possible = sum(entry[3] for entry in entries)
    for _, evidence, confidence, weight in entries:
      effective = confidence * weight
      numerator += evidence * effective
      support += effective
    evidence = np.divide(
      numerator, support, out=np.zeros_like(numerator), where=support > 0
    )
    reliability = np.clip(support / possible, 0, 1)
    hop = (
      float(np.median(np.diff(track.times)))
      if count > 1
      else float(track.metadata.get("hop_sec", self.config.smoothing_sec))
    )
    sigma = self.config.smoothing_sec / max(hop, 1e-9)
    if sigma > 0 and count > 1:
      evidence = gaussian_filter1d(evidence, sigma=sigma, mode="nearest")
      reliability = gaussian_filter1d(reliability, sigma=sigma, mode="nearest")
    eligible = reliability >= self.config.confidence_threshold
    gated = np.where(eligible, evidence, 0)
    distance = max(1, round(self.config.minimum_separation_sec / max(hop, 1e-9)))
    events, properties = find_peaks(
      gated, height=self.config.peak_threshold, distance=distance
    )
    targets = np.zeros(count)
    if self.config.peak_selection:
      width = self.config.target_width_sec
      for event in events:
        distance_sec = np.abs(track.times - track.times[event])
        targets = np.maximum(
          targets,
          gated[event] * np.exp(-0.5 * (distance_sec / max(width / 2, 1e-9)) ** 2),
        )
    else:
      targets = gated
    # With peak selection, non-events are unknown rather than fabricated
    # negatives. Dense evidence mode may supervise reliable low evidence.
    reliability = np.where(
      (targets > 0) if self.config.peak_selection else eligible,
      reliability,
      0,
    )
    return BoundaryTargets(
      track.times.copy(),
      targets.astype(np.float32),
      reliability.astype(np.float32),
      evidence.astype(np.float32),
      events.astype(int),
      {
        "config": asdict(self.config),
        "evidence": [entry[0] for entry in entries],
        "event_heights": properties.get("peak_heights", np.empty(0)).tolist(),
        "interpretation": (
          "acoustic_transition_candidates_not_verified_phone_boundaries"
        ),
      },
    )

  def align(self, targets: BoundaryTargets, centers, frame_valid):
    """Pool high-resolution soft evidence onto the verified neural grid."""
    centers = np.asarray(centers, dtype=np.float64)
    frame_valid = np.asarray(frame_valid, dtype=bool)
    if centers.shape != frame_valid.shape or centers.ndim != 1:
      raise ValueError("Boundary alignment grid is invalid")
    output = np.full(len(centers), np.nan, dtype=np.float32)
    confidence = np.zeros(len(centers), dtype=np.float32)
    if not len(targets.times):
      return output, confidence
    radius = self.config.target_width_sec
    for index, center in enumerate(centers):
      if not frame_valid[index]:
        continue
      if center - targets.times[0] < radius or targets.times[-1] - center < radius:
        continue
      use = np.abs(targets.times - center) <= radius
      use &= targets.reliability >= self.config.confidence_threshold
      if use.any():
        best = np.flatnonzero(use)[np.argmax(targets.targets[use])]
        output[index] = targets.targets[best]
        confidence[index] = targets.reliability[best]
    return output, confidence

  def calibrate(self, examples, *, thresholds=None, tolerances=(0.01, 0.02, 0.04)):
    """Choose an event threshold using training/development verified boundaries."""
    thresholds = thresholds or np.linspace(0.2, 0.8, 13)
    candidates = []
    for threshold in thresholds:
      tp = fp = fn = 0
      for partition, targets, verified_times in examples:
        if partition in {"test", "protected"}:
          raise ValueError(
            "Boundary teacher calibration cannot use protected test data"
          )
        predicted = targets.times[
          (targets.evidence >= threshold)
          & (targets.reliability >= self.config.confidence_threshold)
        ]
        matched_pred = set()
        matched_true = set()
        tolerance = tolerances[1] if len(tolerances) > 1 else tolerances[0]
        pairs = sorted(
          (
            (abs(float(left - right)), i, j)
            for i, left in enumerate(predicted)
            for j, right in enumerate(verified_times)
            if abs(float(left - right)) <= tolerance
          )
        )
        for _, i, j in pairs:
          if i not in matched_pred and j not in matched_true:
            matched_pred.add(i)
            matched_true.add(j)
        tp += len(matched_pred)
        fp += len(predicted) - len(matched_pred)
        fn += len(verified_times) - len(matched_true)
      f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
      candidates.append((f1, -float(threshold), float(threshold), tp, fp, fn))
    _, _, threshold, tp, fp, fn = max(candidates)
    return {
      "peak_threshold": threshold,
      "true_positives": tp,
      "false_positives": fp,
      "false_negatives": fn,
      "calibration_partitions": "training_or_development_only",
    }
