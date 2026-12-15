"""Matched-capacity NumPy linear regression and classification probes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LinearProbe:
  task: str
  regularization: float = 1e-4
  weights: np.ndarray | None = None
  classes: np.ndarray | None = None

  def fit(self, inputs: np.ndarray, targets: np.ndarray) -> LinearProbe:
    x = np.asarray(inputs, dtype=np.float64)
    y = np.asarray(targets)
    if x.ndim != 2 or len(x) != len(y) or not len(x):
      raise ValueError("Probe inputs must be a nonempty 2D matrix matching targets")
    design = np.column_stack([x, np.ones(len(x))])
    if self.task == "regression":
      output = y.astype(np.float64).reshape(len(y), -1)
    elif self.task == "classification":
      self.classes = np.unique(y)
      output = (y[:, None] == self.classes[None, :]).astype(np.float64)
    else:
      raise ValueError("task must be regression or classification")
    return self.fit_statistics(design.T @ design, design.T @ output, self.classes)

  def fit_statistics(
    self, gram: np.ndarray, cross: np.ndarray, classes: np.ndarray | None = None
  ) -> LinearProbe:
    """Fit the same ridge objective from bounded-memory accumulated batches."""
    self.classes = classes
    penalty = np.eye(len(gram)) * self.regularization
    penalty[-1, -1] = 0
    self.weights = np.linalg.solve(gram + penalty, cross)
    return self

  def predict(self, inputs: np.ndarray) -> np.ndarray:
    if self.weights is None:
      raise RuntimeError("Probe is not fitted")
    x = np.asarray(inputs, dtype=np.float64)
    scores = np.column_stack([x, np.ones(len(x))]) @ self.weights
    if self.task == "classification":
      return self.classes[np.argmax(scores, axis=1)]
    return scores[:, 0] if scores.shape[1] == 1 else scores
