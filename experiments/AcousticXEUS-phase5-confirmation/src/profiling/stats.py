"""Benchmark summary calculations."""

from __future__ import annotations

import math
import statistics


def summarize(values: list[float]) -> dict[str, float | int]:
  if not values:
    raise ValueError("Cannot summarize an empty measurement list")
  ordered = sorted(values)
  rank = max(0, math.ceil(0.95 * len(ordered)) - 1)
  return {
    "count": len(values),
    "mean_sec": statistics.fmean(values),
    "median_sec": statistics.median(values),
    "stddev_sec": statistics.pstdev(values),
    "p95_sec": ordered[rank],
  }
