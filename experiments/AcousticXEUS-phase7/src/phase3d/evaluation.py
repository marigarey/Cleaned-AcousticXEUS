"""Acoustic reconstruction and one-to-one boundary evaluation."""

from __future__ import annotations

import numpy as np

from src.phase3c.evaluation import paired, phone_analysis, score_tokens, summarize


def reconstruction_metrics(predictions, targets, valid, reliability, groups):
  predictions = np.asarray(predictions)
  targets = np.asarray(targets)
  valid = np.asarray(valid, dtype=bool)
  reliability = np.asarray(reliability, dtype=float)
  if not (
    predictions.shape == targets.shape == valid.shape == reliability.shape
    and predictions.ndim == 2
  ):
    raise ValueError("Reconstruction metric arrays must share [frame, feature]")
  valid &= np.isfinite(predictions) & np.isfinite(targets) & np.isfinite(reliability)
  reliability = np.where(valid, np.clip(reliability, 0, 1), 0)
  result = {"features": {}, "groups": {}}
  offset = 0
  group_values = []
  for group, names in groups.items():
    feature_values = []
    for index, name in enumerate(names, start=offset):
      support = reliability[:, index].sum()
      keep = valid[:, index] & (reliability[:, index] > 0)
      error = np.abs(predictions[keep, index] - targets[keep, index])
      mae = float((error * reliability[keep, index]).sum() / support) if support else None
      result["features"][name] = {
        "mae": mae,
        "valid_targets": int(valid[:, index].sum()),
        "reliability_support": float(support),
      }
      if mae is not None:
        feature_values.append(mae)
    group_mae = float(np.mean(feature_values)) if feature_values else None
    result["groups"][group] = {
      "mae": group_mae,
      "features_with_support": len(feature_values),
    }
    if group_mae is not None:
      group_values.append(group_mae)
    offset += len(names)
  result["group_macro_mae"] = float(np.mean(group_values)) if group_values else None
  result["valid_targets"] = int(valid.sum())
  result["reliability_support"] = float(reliability.sum())
  return result


def _match_events(predicted, reference, tolerance):
  pairs = sorted(
    (
      (abs(float(left - right)), i, j)
      for i, left in enumerate(predicted)
      for j, right in enumerate(reference)
      if abs(float(left - right)) <= tolerance
    )
  )
  used_predicted, used_reference, errors = set(), set(), []
  for error, i, j in pairs:
    if i not in used_predicted and j not in used_reference:
      used_predicted.add(i)
      used_reference.add(j)
      errors.append(error)
  return used_predicted, used_reference, errors


def boundary_event_metrics(
  probabilities,
  timestamps,
  reference_times,
  *,
  threshold=0.5,
  tolerances=(0.01, 0.02, 0.04),
):
  probabilities = np.asarray(probabilities, dtype=float)
  timestamps = np.asarray(timestamps, dtype=float)
  reference = np.asarray(reference_times, dtype=float)
  if probabilities.shape != timestamps.shape or probabilities.ndim != 1:
    raise ValueError("Boundary probabilities and timestamps must be vectors")
  finite = np.isfinite(probabilities) & np.isfinite(timestamps)
  candidates = timestamps[finite & (probabilities >= threshold)]
  # Reduce consecutive positive frames to the strongest event.
  indices = np.flatnonzero(finite & (probabilities >= threshold))
  events = []
  if len(indices):
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    events = [timestamps[group[np.argmax(probabilities[group])]] for group in groups]
  events = np.asarray(events, dtype=float)
  result = {"predicted_events": len(events), "reference_events": len(reference)}
  timing_errors = None
  for tolerance in tolerances:
    matched_pred, matched_ref, errors = _match_events(events, reference, tolerance)
    tp, fp, fn = (
      len(errors),
      len(events) - len(matched_pred),
      len(reference) - len(matched_ref),
    )
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    result[f"within_{round(tolerance * 1000)}ms"] = {
      "true_positives": tp,
      "precision": precision,
      "recall": recall,
      "f1": 2 * precision * recall / (precision + recall)
      if precision + recall
      else 0.0,
    }
    if tolerance == max(tolerances):
      timing_errors = errors
  result["mean_absolute_timing_error_sec"] = (
    float(np.mean(timing_errors)) if timing_errors else None
  )
  result["candidate_frames"] = len(candidates)
  return result


def short_phone_recall(
  predicted_boundaries, intervals, *, threshold_sec=0.04, tolerance=0.02
):
  short = [
    interval
    for interval in intervals
    if interval.get("kind", "known") == "known"
    and interval["end_sec"] - interval["start_sec"] < threshold_sec
  ]
  predicted = np.asarray(predicted_boundaries, dtype=float)
  recovered = sum(
    np.any(np.abs(predicted - interval["start_sec"]) <= tolerance)
    and np.any(np.abs(predicted - interval["end_sec"]) <= tolerance)
    for interval in short
  )
  return {
    "short_phones": len(short),
    "recovered": int(recovered),
    "recall": recovered / len(short) if short else None,
  }


__all__ = [
  "boundary_event_metrics",
  "paired",
  "phone_analysis",
  "reconstruction_metrics",
  "score_tokens",
  "short_phone_recall",
  "summarize",
]
