"""Split-isolated linear probe training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.probes.evaluation import classification_metrics, regression_metrics
from src.probes.models import LinearProbe
from src.probes.targets import valid_target_mask


@dataclass(frozen=True)
class ProbeSplit:
  inputs: np.ndarray
  targets: np.ndarray
  speakers: np.ndarray
  languages: np.ndarray


def validate_split_isolation(
  train: ProbeSplit,
  validation: ProbeSplit,
  test: ProbeSplit,
  *,
  require_language_disjoint: bool = False,
) -> None:
  fields = ("speakers", "languages") if require_language_disjoint else ("speakers",)
  for field in fields:
    groups = [
      set(getattr(split, field).tolist()) - {None, "unknown"}
      for split in (train, validation, test)
    ]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
      raise ValueError(f"Probe {field} are not disjoint across partitions")


def train_probe(
  train: ProbeSplit,
  validation: ProbeSplit,
  test: ProbeSplit,
  *,
  task: str,
  regularizations: tuple[float, ...] = (1e-6, 1e-4, 1e-2, 1.0),
  require_language_disjoint: bool = False,
) -> dict[str, Any]:
  validate_split_isolation(
    train,
    validation,
    test,
    require_language_disjoint=require_language_disjoint,
  )

  def filtered(split: ProbeSplit) -> tuple[np.ndarray, np.ndarray]:
    mask = valid_target_mask(split.targets)
    return split.inputs[mask], split.targets[mask]

  x_train, y_train = filtered(train)
  x_validation, y_validation = filtered(validation)
  x_test, y_test = filtered(test)
  metric = regression_metrics if task == "regression" else classification_metrics
  candidates = []
  for regularization in regularizations:
    probe = LinearProbe(task, regularization).fit(x_train, y_train)
    scores = metric(y_validation, probe.predict(x_validation))
    objective = scores["rmse"] if task == "regression" else -scores["macro_f1"]
    candidates.append((objective, regularization, probe, scores))
  _, regularization, probe, validation_scores = min(
    candidates, key=lambda item: item[0]
  )
  return {
    "task": task,
    "speaker_disjoint": True,
    "language_disjoint": require_language_disjoint,
    "selected_regularization": regularization,
    "train_samples": len(x_train),
    "validation_samples": len(x_validation),
    "test_samples": len(x_test),
    "validation": validation_scores,
    "test": metric(y_test, probe.predict(x_test)),
  }


def fit_batched_probe(
  features,
  targets: np.ndarray,
  partitions: dict[str, np.ndarray],
  *,
  task: str,
  regularizations: list[float],
  batch_size: int,
  shuffled_train: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
  """Use train-only moments and ridge statistics, then select on validation."""
  train = partitions["train"]
  train_y = targets[train] if shuffled_train is None else shuffled_train
  classes = np.unique(train_y) if task == "classification" else None
  if any(not len(ids) for ids in partitions.values()) or (
    classes is not None and len(classes) < 2
  ):
    raise ValueError("Insufficient valid data for probe fitting")

  def batches(ids):
    for start in range(0, len(ids), batch_size):
      yield ids[start : start + batch_size]

  def values(ids):
    return np.asarray(features(ids), dtype=np.float64)

  sample = values(train[:1])
  width = sample.shape[1]
  num = np.zeros(width)
  total = np.zeros(width)
  squares = np.zeros(width)
  for ids in batches(train):
    matrix = values(ids)
    finite = np.isfinite(matrix)
    matrix = np.where(finite, matrix, 0)
    num += finite.sum(axis=0)
    total += matrix.sum(axis=0)
    squares += np.square(matrix).sum(axis=0)
  average = np.divide(total, num, out=np.zeros_like(total), where=num > 0)
  variance = (
    np.divide(squares, num, out=np.zeros_like(total), where=num > 0) - average**2
  )
  active = num > 0
  scale = np.where(variance > 1e-12, np.sqrt(np.maximum(variance, 0)), 1.0)
  y_mean = float(train_y.mean()) if classes is None else 0.0
  y_scale = (float(train_y.std()) or 1.0) if classes is None else 1.0

  def normalize(matrix):
    # Acoustic input gaps use the training mean. Supervised targets are never imputed.
    standardized = np.where(np.isfinite(matrix), (matrix - average) / scale, 0)
    return standardized[:, active]

  size = int(active.sum()) + 1
  gram = np.zeros((size, size))
  cross = np.zeros((size, len(classes) if classes is not None else 1))
  cursor = 0
  for ids in batches(train):
    design = np.column_stack([normalize(values(ids)), np.ones(len(ids))])
    observed = train_y[cursor : cursor + len(ids)]
    cursor += len(ids)
    response = (
      ((observed - y_mean) / y_scale)[:, None]
      if classes is None
      else (observed[:, None] == classes[None, :])
    )
    gram += design.T @ design
    cross += design.T @ response

  def predict(probe, ids):
    output = np.concatenate(
      [probe.predict(normalize(values(chunk))) for chunk in batches(ids)]
    )
    return output * y_scale + y_mean if classes is None else output

  metric = regression_metrics if task == "regression" else classification_metrics
  validation = partitions["validation"]
  best = None
  for regularization in sorted(regularizations):
    probe = LinearProbe(task, regularization).fit_statistics(gram, cross, classes)
    scores = metric(targets[validation], predict(probe, validation))
    criterion = scores["rmse"] if task == "regression" else -scores["macro_f1"]
    if best is None or criterion < best[0]:
      best = criterion, probe, scores
  _, selected, scores = best
  prediction = predict(selected, partitions["test"])
  return {
    "selected_regularization": selected.regularization,
    "validation": scores,
    "test": metric(targets[partitions["test"]], prediction),
    "input_dimensions": width,
    "train_observed_input_dimensions": int(active.sum()),
    "train_target_mean": y_mean if classes is None else None,
    "train_target_scale": y_scale if classes is None else None,
  }, prediction
