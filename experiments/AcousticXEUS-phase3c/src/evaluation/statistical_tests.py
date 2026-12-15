"""Cluster-aware paired bootstrap intervals for model differences."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np


def paired_bootstrap_difference(
  left: list[dict[str, Any]],
  right: list[dict[str, Any]],
  metric: Callable[[list[dict[str, Any]]], float],
  *,
  cluster_field: str,
  repetitions: int = 2000,
  seed: int = 0,
) -> dict[str, float | int]:
  if repetitions < 1:
    raise ValueError("repetitions must be positive")
  right_by_id = {row["utt_id"]: row for row in right}
  if len(right_by_id) != len(right) or {row["utt_id"] for row in left} != set(
    right_by_id
  ):
    raise ValueError("Paired bootstrap requires identical unique utterance membership")
  clusters: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
  for row in left:
    cluster = row.get(cluster_field)
    if cluster is None:
      raise ValueError(f"Missing bootstrap cluster field {cluster_field!r}")
    clusters[str(cluster)].append((row, right_by_id[row["utt_id"]]))
  keys = sorted(clusters)
  if not keys:
    raise ValueError("Cannot bootstrap an empty comparison")
  rng = np.random.default_rng(seed)
  differences = np.empty(repetitions, dtype=np.float64)
  for index in range(repetitions):
    sampled = rng.choice(keys, size=len(keys), replace=True)
    left_sample, right_sample = [], []
    for cluster in sampled:
      for left_row, right_row in clusters[str(cluster)]:
        left_sample.append(left_row)
        right_sample.append(right_row)
    differences[index] = metric(left_sample) - metric(right_sample)
  observed = metric(left) - metric(right)
  low, high = np.quantile(differences, [0.025, 0.975])
  return {
    "difference": float(observed),
    "ci95_low": float(low),
    "ci95_high": float(high),
    "bootstrap_repetitions": repetitions,
    "clusters": len(keys),
    "seed": seed,
  }
