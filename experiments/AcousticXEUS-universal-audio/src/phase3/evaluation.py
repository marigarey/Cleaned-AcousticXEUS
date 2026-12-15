"""Development-only experiment evaluation and deterministic model selection."""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from functools import lru_cache
from typing import Any

import numpy as np

from src.evaluation.alignment import align_phones
from src.evaluation.articulatory_errors import DIMENSIONS, describe_phone
from src.evaluation.metrics import aggregate, token_metrics
from src.evaluation.statistical_tests import paired_bootstrap_difference

_describe = lru_cache(maxsize=4096)(describe_phone)


def evaluate_decoded(rows: list[dict[str, Any]]) -> dict[str, Any]:
  summary = aggregate(rows)
  summary.update(
    {
      "empty_prediction_rate": (
        100 * sum(not row["hypothesis_tokens"] for row in rows) / len(rows)
        if rows
        else None
      ),
      "predicted_phones": sum(len(row["hypothesis_tokens"]) for row in rows),
      "evaluation_coverage": (
        sum(not row.get("error") for row in rows) / len(rows) if rows else 0
      ),
      "failures": sum(bool(row.get("error")) for row in rows),
      "feature_reference_phones": sum(
        row["reference_phone_count"] for row in rows if row["fed"] is not None
      ),
    }
  )
  return summary


def score(record, tokens, *, error=None, features=True):
  # A failed system returned no phones. Keep its reference in the denominator.
  return {
    **{
      key: record[key]
      for key in (
        "utt_id",
        "cohort",
        "language",
        "recording_id",
        "recording_cluster",
        "duration_sec",
      )
    },
    "error": error,
    **token_metrics(record["reference"], tokens, features=features),
  }


def confidence_events(rows):
  for row in rows:
    confidence = row.get("phone_confidence_proxy")
    if confidence is None:
      continue
    for step in align_phones(row["reference_tokens"], row["hypothesis_tokens"]):
      if step.predicted_index is not None:
        yield confidence[step.predicted_index], int(step.operation == "match")


def reliability(events, threshold=None):
  if not events:
    return None
  confidence, correct = np.asarray(events).T
  bins = []
  ece = 0.0
  assigned = np.minimum((confidence * 10).astype(int), 9)
  for index in range(10):
    own = assigned == index
    count = int(own.sum())
    if count:
      proxy, accuracy = float(confidence[own].mean()), float(correct[own].mean())
      ece += count / len(correct) * abs(proxy - accuracy)
      bins.append(
        {"bin": index, "count": count, "confidence": proxy, "accuracy": accuracy}
      )
  p = np.clip(confidence, 1e-12, 1 - 1e-12)

  def operating_point(value):
    keep = confidence >= value
    return {
      "threshold": value,
      "coverage": float(keep.mean()),
      "risk": float(1 - correct[keep].mean()) if keep.any() else None,
    }

  return {
    "event": "emitted_phone_is_exact_match_in_deterministic_edit_alignment",
    "count": len(events),
    "ece": ece,
    "brier": float(np.mean((confidence - correct) ** 2)),
    "nll": float(-np.mean(correct * np.log(p) + (1 - correct) * np.log1p(-p))),
    "reliability_bins": bins,
    "risk_coverage": [operating_point(float(t)) for t in np.linspace(0, 1, 21)],
    "selected_operating_point": operating_point(threshold)
    if threshold is not None
    else None,
  }


def summarize_rows(
  rows,
  baseline=None,
  *,
  repetitions=200,
  seed=0,
  threshold=None,
  include_confidence=True,
):
  cohorts = {}
  for cohort in sorted({row["cohort"] for row in rows}):
    items = [row for row in rows if row["cohort"] == cohort]
    groups = defaultdict(lambda: defaultdict(list))
    operations = defaultdict(lambda: defaultdict(Counter))
    weights = defaultdict(list)
    uncertainty = defaultdict(list)
    for row in items:
      duration = row["duration_sec"]
      bucket = "<0.5s" if duration < 0.5 else "0.5–2s" if duration < 2 else ">=2s"
      for key in ("language", "recording_id"):
        groups[key][row[key]].append(row)
      groups["duration"][bucket].append(row)
      for key, value in row.get("acoustic_conditions", {}).items():
        groups[f"acoustic:{key}"][value].append(row)
      for key, value in row.get("mean_fusion_weights", {}).items():
        if value is not None:
          weights[key].append(value)
      for key, value in row.get("uncertainty", {}).items():
        if value is not None:
          uncertainty[key].append(value)
      for step in align_phones(row["reference_tokens"], row["hypothesis_tokens"]):
        phone = step.reference_phone
        if phone is None:
          operations["inserted_phone"][step.predicted_phone]["insertion"] += 1
          continue
        operations["phone"][phone][step.operation] += 1
        description = _describe(phone)
        for key in DIMENSIONS:
          value = description.get(key) or "unavailable"
          operations[key][value][step.operation] += 1
    summary = evaluate_decoded(items)
    summary["strata"] = {
      name: {key: evaluate_decoded(values) for key, values in buckets.items()}
      for name, buckets in groups.items()
    }
    summary["phone_strata"] = {
      name: {key: dict(counts) for key, counts in buckets.items()}
      for name, buckets in operations.items()
    }
    summary["fusion_weight_distribution_of_utterance_means"] = {
      head: {
        "mean": float(np.mean(values)),
        "quantiles_05_50_95": np.quantile(values, [0.05, 0.50, 0.95]).tolist(),
      }
      for head, values in weights.items()
    }
    summary["uncertainty_means"] = {
      name: float(np.mean(values)) for name, values in uncertainty.items()
    }
    if include_confidence:
      summary["confidence"] = reliability(list(confidence_events(items)), threshold)
    if baseline is not None:
      paired = [row for row in baseline if row["cohort"] == cohort]

      def per(sample):
        return (
          100
          * sum(row["errors"] for row in sample)
          / sum(row["reference_phone_count"] for row in sample)
        )

      clusters = len({row["recording_cluster"] for row in items})
      summary["paired_micro_per_minus_A0"] = (
        paired_bootstrap_difference(
          items,
          paired,
          per,
          cluster_field="recording_cluster",
          repetitions=repetitions,
          seed=seed,
        )
        if clusters >= 2
        else {
          "difference": per(items) - per(paired),
          "clusters": clusters,
          "ci95_low": None,
          "ci95_high": None,
        }
      )
    cohorts[cohort] = summary
  return cohorts


def grid_candidates(space: dict[str, list[Any]], *, seed: int, budget: int | None):
  names = tuple(sorted(space))
  if any(not space[name] for name in names):
    raise ValueError("Grid search space must contain nonempty value lists")
  grid = list(itertools.product(*(space[name] for name in names)))
  if budget is not None:
    if budget < 1:
      raise ValueError("Grid search budget must be positive")
    if budget < len(grid):
      rng = np.random.default_rng(seed)
      grid = [grid[i] for i in sorted(rng.choice(len(grid), budget, replace=False))]
  return [dict(zip(names, values, strict=True)) for values in grid]
