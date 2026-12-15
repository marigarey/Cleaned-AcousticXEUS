"""Fit matched linear probes on disk-backed aligned tasks and bootstrap layers."""

from __future__ import annotations

import json
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np

from src.artifacts import atomic_savez, atomic_write_json
from src.config import file_sha256
from src.probes.alignment import CLASS, LEVELS, NUMERIC, rep_key
from src.probes.controls import mean_or_majority, shuffled_labels
from src.probes.corpus import PARTITIONS
from src.probes.evaluation import classification_metrics, regression_metrics
from src.probes.matrices import RandomRows, open_arrays
from src.probes.storage import allocated, npz_write_bound
from src.probes.targets import acoustic_baseline_columns, valid_target_mask
from src.probes.training import fit_batched_probe


def paired_layer_effects(
  truth: np.ndarray,
  estimates: dict,
  recordings: np.ndarray,
  *,
  task: str,
  repetitions: int,
  seed: int,
) -> dict:
  clusters, inverse = np.unique(recordings, return_inverse=True)
  support = np.bincount(inverse)
  count = len(clusters)
  rng = np.random.default_rng(seed)
  draws = (
    rng.multinomial(count, np.full(count, 1 / count), size=repetitions)
    if count > 1
    else None
  )
  totals = {}
  for layer, prediction in estimates.items():
    value = (
      (prediction == truth).astype(float)
      if task == "classification"
      else np.abs(prediction - truth)
    )
    totals[layer] = np.bincount(inverse, weights=value)
  result = {}
  for left, right in combinations(estimates, 2):
    delta = totals[left] - totals[right]
    interval = (
      np.quantile((draws @ delta) / (draws @ support), (0.025, 0.975)).tolist()
      if draws is not None
      else None
    )
    result[f"{left} minus {right}"] = {
      "difference": float(delta.sum() / len(truth)),
      "ci95": interval,
    }
  return {
    "metric": "accuracy" if task == "classification" else "mae",
    "recordings": count,
    "repetitions": repetitions,
    "orientation": "left minus right",
    "effects": result,
  }


def _label_metrics(report: dict, catalog: dict) -> dict:
  reverse = {str(code): label for label, code in catalog.items()}
  for section in ("test", "validation"):
    if section not in report:
      continue
    metrics = report[section]
    metrics["classes"] = [reverse[k] for k in metrics["classes"]]
    for name in ("per_class_f1", "per_class_support"):
      metrics[name] = {reverse[k]: value for k, value in metrics[name].items()}
  return report


def _acoustic_batch(matrix, columns, ids):
  return matrix[np.ix_(ids, columns)]


def run_sharded(
  matrix_root: Path,
  output: Path,
  rows: list[dict],
  config: dict,
  *,
  guard=None,
) -> dict:
  matrices = json.loads((matrix_root / "index.json").read_text())
  layers = matrices["layers"]
  settings = config["probe"]
  seed = config["experiment"]["seed"]
  groups = np.asarray([row["source_recording_sha256"] for row in rows])
  partitions = np.asarray([row["partition"] for row in rows])
  reports = {}
  for level in LEVELS:
    names = [
      "row_ids",
      "local_ids",
      "numeric",
      "classes",
      "acoustic",
      *[f"rep_{rep_key(layer)}" for layer in layers],
    ]
    if matrices.get("store_random", True):
      names.append("random")
    data = open_arrays(matrix_root, level, names)
    row_ids = data["row_ids"]
    random = data.get("random")
    if random is None and config["controls"]["random_representations"]:
      random = RandomRows(row_ids, len(rows), matrices["widths"][level], seed, level)
    split = partitions[row_ids]
    reports[level] = {}
    for task, available in (("regression", NUMERIC), ("classification", CLASS)):
      for target in config["targets"][task]:
        if (level, target) in {("frame", "phone_duration_sec"), ("phone", "boundary")}:
          continue
        location = output / level / target
        report_path = location / "result.json"
        prediction_path = location / "predictions.npz"
        if report_path.is_file():
          report = json.loads(report_path.read_text())
          if report.get("predictions_sha256") and report[
            "predictions_sha256"
          ] != file_sha256(prediction_path):
            raise ValueError(f"Altered probe predictions: {level}/{target}")
          reports[level][target] = report
          continue
        y = data["numeric" if task == "regression" else "classes"][
          :, available.index(target)
        ]
        mask = valid_target_mask(y) if task == "regression" else y >= 0
        selected = {part: np.flatnonzero((split == part) & mask) for part in PARTITIONS}
        support = {part: len(values) for part, values in selected.items()}
        report = {
          "task": task,
          "support": support,
          "masked": {
            part: int((split == part).sum()) - support[part] for part in PARTITIONS
          },
        }
        catalog = matrices["labels"][level].get(target, {})
        if task == "classification":
          report["class_support"] = {
            part: {
              label: int((y[ids] == code).sum()) for label, code in catalog.items()
            }
            for part, ids in selected.items()
          }
        if not all(support.values()) or (
          task == "classification" and len(np.unique(y[selected["train"]])) < 2
        ):
          report["status"] = "insufficient_partition_or_training_class_support"
          if guard is not None:
            guard.admit(
              len(json.dumps(report).encode()) * 2 + 8192, "writing probe receipt"
            )
          atomic_write_json(report_path, report)
          if guard is not None:
            guard.committed(report_path)
          reports[level][target] = report
          continue
        metric = regression_metrics if task == "regression" else classification_metrics
        truth = y[selected["test"]]
        results, predictions = {}, {}

        controls = config["controls"]
        jobs = {}
        for layer in layers:
          matrix = data[f"rep_{rep_key(layer)}"]
          jobs[layer] = (matrix.__getitem__, None)
          if controls["shuffled_labels"]:
            jobs[f"{layer}/shuffled_labels"] = (
              matrix.__getitem__,
              shuffled_labels(y[selected["train"]], seed),
            )
        if controls["mean_or_majority"]:
          value = mean_or_majority(y[selected["train"]], task)
          result = {"test": metric(truth, np.full(truth.shape, value))}
          results["mean_or_majority"] = (
            _label_metrics(result, catalog) if task == "classification" else result
          )
        if controls["random_representations"]:
          jobs["random_matched_capacity"] = (random.__getitem__, None)
        if controls["explicit_acoustic_features"]:
          columns = acoustic_baseline_columns(target)
          jobs["explicit_acoustics"] = (
            partial(_acoustic_batch, data["acoustic"], columns),
            None,
          )
        for name, (feature, shuffled) in jobs.items():
          result, prediction = fit_batched_probe(
            feature,
            y,
            selected,
            task=task,
            regularizations=settings["regularization"],
            batch_size=settings["batch_size"],
            shuffled_train=shuffled,
          )
          results[name] = (
            _label_metrics(result, catalog) if task == "classification" else result
          )
          if name in layers:
            predictions[name] = prediction
        report["status"] = "complete"
        report["results"] = results
        report["paired_layer_effects"] = paired_layer_effects(
          truth,
          predictions,
          groups[row_ids[selected["test"]]],
          task=task,
          repetitions=settings["bootstrap_repetitions"],
          seed=seed,
        )
        slices = {
          "truth": truth,
          "row_ids": row_ids[selected["test"]],
          "local_ids": data["local_ids"][selected["test"]],
          **{
            f"prediction_{rep_key(layer)}": values
            for layer, values in predictions.items()
          },
        }
        previous = 0
        if guard is not None:
          previous = allocated(prediction_path)
          guard.admit(
            npz_write_bound(slices), f"writing predictions for {level}/{target}"
          )
        atomic_savez(prediction_path, **slices)
        if guard is not None:
          guard.committed(prediction_path, replaced=previous)
        report["predictions_sha256"] = file_sha256(prediction_path)
        if guard is not None:
          guard.admit(
            len(json.dumps(report).encode()) * 2 + 8192, "writing probe receipt"
          )
        atomic_write_json(report_path, report)
        if guard is not None:
          guard.committed(report_path)
        reports[level][target] = report
  return {"matrix_identity": matrices["identity"], "layers": layers, "probes": reports}
