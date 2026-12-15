"""Regression and classification probe metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr


def regression_metrics(
  target: np.ndarray, prediction: np.ndarray
) -> dict[str, float | None]:
  target, prediction = (
    np.asarray(target, dtype=float),
    np.asarray(prediction, dtype=float),
  )
  residual = prediction - target
  total = np.sum((target - target.mean()) ** 2)
  correlation_defined = (
    len(target) > 1 and np.ptp(target) > 0 and np.ptp(prediction) > 0
  )
  return {
    "mae": float(np.mean(np.abs(residual))),
    "rmse": float(np.sqrt(np.mean(residual**2))),
    "r2": float(1 - np.sum(residual**2) / total) if total else None,
    "pearson": float(pearsonr(target, prediction).statistic)
    if correlation_defined
    else None,
    "spearman": float(spearmanr(target, prediction).statistic)
    if correlation_defined
    else None,
  }


def classification_metrics(
  target: np.ndarray, prediction: np.ndarray
) -> dict[str, Any]:
  target, prediction = np.asarray(target), np.asarray(prediction)
  if target.shape != prediction.shape:
    raise ValueError("Targets and predictions must have the same shape")
  classes, codes = np.unique(np.concatenate([target, prediction]), return_inverse=True)
  indices = codes[: len(target)] * len(classes) + codes[len(target) :]
  matrix = np.bincount(indices, minlength=len(classes) ** 2).reshape(
    len(classes), len(classes)
  )
  recalls, f1s, per_class = [], [], {}
  for index, value in enumerate(classes):
    tp = matrix[index, index]
    precision = tp / matrix[:, index].sum() if matrix[:, index].sum() else 0.0
    recall = tp / matrix[index].sum() if matrix[index].sum() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    if matrix[index].sum():
      recalls.append(recall)
    f1s.append(f1)
    per_class[str(value)] = f1
  return {
    "accuracy": float(np.mean(target == prediction)),
    "balanced_accuracy": float(np.mean(recalls)),
    "macro_f1": float(np.mean(f1s)),
    "per_class_f1": per_class,
    "per_class_support": {
      str(value): int(matrix[index].sum()) for index, value in enumerate(classes)
    },
    "classes": [str(value) for value in classes],
    "confusion_matrix": matrix.tolist(),
  }
