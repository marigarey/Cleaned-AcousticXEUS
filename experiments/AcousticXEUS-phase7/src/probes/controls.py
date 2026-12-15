"""Probe controls for capacity, labels, and representation artifacts."""

from __future__ import annotations

import numpy as np


def mean_or_majority(targets: np.ndarray, task: str) -> object:
  values = np.asarray(targets)
  if task == "regression":
    return float(np.nanmean(values.astype(float)))
  classes, counts = np.unique(values, return_counts=True)
  return classes[np.argmax(counts)]


def shuffled_labels(targets: np.ndarray, seed: int) -> np.ndarray:
  rng = np.random.default_rng(seed)
  return rng.permutation(np.asarray(targets))


def random_representations(shape: tuple[int, int], seed: int) -> np.ndarray:
  return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
