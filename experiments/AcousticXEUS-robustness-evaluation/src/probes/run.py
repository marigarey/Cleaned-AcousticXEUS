"""Run matched-capacity layer-wise probes from pre-aligned NPZ partitions."""

from __future__ import annotations

import argparse
import json

import numpy as np

from src.artifacts import atomic_write_json
from src.probes.controls import (
  mean_or_majority,
  random_representations,
  shuffled_labels,
)
from src.probes.evaluation import classification_metrics, regression_metrics
from src.probes.sharded import run_sharded as run_sharded
from src.probes.training import ProbeSplit, train_probe


def _split(archive: np.lib.npyio.NpzFile, name: str) -> ProbeSplit:
  return ProbeSplit(
    archive[f"{name}_inputs"],
    archive[f"{name}_targets"],
    archive[f"{name}_speakers"],
    archive[f"{name}_languages"],
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--layer", action="append", required=True, help="NAME=aligned.npz"
  )
  parser.add_argument("--task", choices=("regression", "classification"), required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--language-disjoint", action="store_true")
  args = parser.parse_args()
  results = {}
  metric = regression_metrics if args.task == "regression" else classification_metrics
  for specification in args.layer:
    name, separator, path = specification.partition("=")
    if not separator:
      raise ValueError("--layer must be NAME=PATH")
    with np.load(path, allow_pickle=True) as archive:
      train, validation, test = (
        _split(archive, split) for split in ("train", "validation", "test")
      )
    result = train_probe(
      train,
      validation,
      test,
      task=args.task,
      require_language_disjoint=args.language_disjoint,
    )
    baseline = mean_or_majority(train.targets, args.task)
    result["mean_or_majority_baseline"] = metric(
      test.targets,
      np.full(test.targets.shape, baseline),
    )
    random_train = ProbeSplit(
      random_representations(train.inputs.shape, args.seed),
      train.targets,
      train.speakers,
      train.languages,
    )
    random_validation = ProbeSplit(
      random_representations(validation.inputs.shape, args.seed + 1),
      validation.targets,
      validation.speakers,
      validation.languages,
    )
    random_test = ProbeSplit(
      random_representations(test.inputs.shape, args.seed + 2),
      test.targets,
      test.speakers,
      test.languages,
    )
    result["random_representation_control"] = train_probe(
      random_train,
      random_validation,
      random_test,
      task=args.task,
      require_language_disjoint=args.language_disjoint,
    )["test"]
    shuffled = ProbeSplit(
      train.inputs,
      shuffled_labels(train.targets, args.seed),
      train.speakers,
      train.languages,
    )
    result["shuffled_label_control"] = train_probe(
      shuffled,
      validation,
      test,
      task=args.task,
      require_language_disjoint=args.language_disjoint,
    )["test"]
    results[name] = result
  report = {
    "task": args.task,
    "seed": args.seed,
    "layers": results,
    "interpretation": (
      "Probe performance measures linearly accessible information; it does not "
      "prove that "
      "the original CTC head uses that information."
    ),
  }
  atomic_write_json(args.output, report)
  print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
  main()
