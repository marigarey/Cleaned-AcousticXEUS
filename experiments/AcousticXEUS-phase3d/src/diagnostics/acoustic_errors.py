"""Confounder-aware descriptive association between acoustic values and phone errors."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from src.artifacts import atomic_write_json


def _bootstrap_rate(
  errors: np.ndarray, groups: np.ndarray, *, repetitions: int, seed: int
) -> tuple[float, float]:
  rng = np.random.default_rng(seed)
  unique = np.unique(groups)
  rates = np.empty(repetitions)
  for index in range(repetitions):
    selected = rng.choice(unique, len(unique), replace=True)
    mask = np.concatenate([np.flatnonzero(groups == group) for group in selected])
    rates[index] = errors[mask].mean()
  return tuple(float(value) for value in np.quantile(rates, [0.025, 0.975]))


def analyze_associations(
  rows: list[dict[str, Any]],
  feature_names: list[str],
  *,
  cluster_field: str = "recording_id",
  bootstrap_repetitions: int = 1000,
  seed: int = 0,
) -> dict[str, Any]:
  """Report correlations and stratified rates; outputs are explicitly non-causal."""
  errors = np.asarray([bool(row["error"]) for row in rows], dtype=np.float64)
  clusters = np.asarray([row.get(cluster_field) for row in rows], dtype=object)
  if any(value is None for value in clusters):
    raise ValueError(f"Every row needs {cluster_field} for correlated bootstrap")
  report = {}
  for feature in feature_names:
    values = np.asarray([row.get(feature, np.nan) for row in rows], dtype=np.float64)
    valid = np.isfinite(values)
    if valid.sum() < 3:
      report[feature] = {"valid": int(valid.sum()), "spearman": None, "bins": []}
      continue
    correlation = spearmanr(values[valid], errors[valid])
    quantiles = np.unique(np.quantile(values[valid], np.linspace(0, 1, 6)))
    bins = []
    for lower, upper in zip(quantiles[:-1], quantiles[1:], strict=True):
      mask = (
        valid
        & (values >= lower)
        & (values <= upper if upper == quantiles[-1] else values < upper)
      )
      if not mask.any():
        continue
      low, high = _bootstrap_rate(
        errors[mask], clusters[mask], repetitions=bootstrap_repetitions, seed=seed
      )
      bins.append(
        {
          "lower": float(lower),
          "upper": float(upper),
          "samples": int(mask.sum()),
          "error_rate": float(errors[mask].mean()),
          "ci95_low": low,
          "ci95_high": high,
        }
      )
    report[feature] = {
      "valid": int(valid.sum()),
      "missing": int((~valid).sum()),
      "spearman": float(correlation.statistic),
      "spearman_pvalue": float(correlation.pvalue),
      "bins": bins,
    }
  by_confounder = {}
  for field in ("language", "speaker_id", "phone"):
    groups: dict[str, list[float]] = defaultdict(list)
    for row, error in zip(rows, errors, strict=True):
      groups[str(row.get(field, "unknown"))].append(float(error))
    by_confounder[field] = {
      group: {"samples": len(values), "error_rate": sum(values) / len(values)}
      for group, values in sorted(groups.items())
    }
  return {
    "associations": report,
    "stratified_by_confounders": by_confounder,
    "interpretation": (
      "Associations are descriptive correlations and are not causal evidence."
    ),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--rows", required=True, help="Aligned phone-level JSONL")
  parser.add_argument("--feature", action="append", required=True)
  parser.add_argument("--cluster-field", default="recording_id")
  parser.add_argument("--bootstrap-repetitions", type=int, default=1000)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  rows = [
    json.loads(line)
    for line in Path(args.rows).read_text(encoding="utf-8").splitlines()
    if line.strip()
  ]
  report = analyze_associations(
    rows,
    args.feature,
    cluster_field=args.cluster_field,
    bootstrap_repetitions=args.bootstrap_repetitions,
    seed=args.seed,
  )
  atomic_write_json(args.output, report)


if __name__ == "__main__":
  main()
