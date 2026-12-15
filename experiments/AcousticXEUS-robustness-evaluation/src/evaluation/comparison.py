"""Strict identity-matched comparison of external phone-recognition artifacts."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.artifacts import atomic_write_json
from src.evaluation.metrics import aggregate, utterance_metrics
from src.evaluation.statistical_tests import paired_bootstrap_difference

IDENTITY_FIELDS = (
  "audio_sha256",
  "clip_start_sec",
  "clip_end_sec",
  "audio_duration_sec",
  "reference_ipa",
  "dataset",
  "split",
  "normalization_protocol",
  "metric_protocol",
)


def load_artifact(path: str | Path) -> dict[str, dict[str, Any]]:
  records: dict[str, dict[str, Any]] = {}
  for line_number, line in enumerate(
    Path(path).read_text(encoding="utf-8").splitlines(), 1
  ):
    if not line.strip():
      continue
    value = json.loads(line)
    utt_id = value.get("utt_id")
    if not utt_id or utt_id in records:
      raise ValueError(f"{path}:{line_number}: missing or duplicate utt_id {utt_id!r}")
    missing = [field for field in IDENTITY_FIELDS if field not in value]
    if missing:
      raise ValueError(f"{path}:{line_number}: missing identity fields {missing}")
    if "prediction_ipa" not in value or "model" not in value:
      raise ValueError(f"{path}:{line_number}: missing prediction_ipa or model")
    records[utt_id] = value
  if not records:
    raise ValueError(f"Prediction artifact is empty: {path}")
  return records


def _same(field: str, left: Any, right: Any) -> bool:
  if field in {"clip_start_sec", "clip_end_sec", "audio_duration_sec"}:
    return math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-6)
  return left == right


def validate_pair(left: dict[str, Any], right: dict[str, Any]) -> None:
  mismatches = [
    field
    for field in IDENTITY_FIELDS
    if not _same(field, left.get(field), right.get(field))
  ]
  if mismatches:
    raise ValueError(
      f"{left['utt_id']}: incompatible evaluation identity fields {mismatches}"
    )
  if left.get("reference_tokens") != right.get("reference_tokens") and (
    left.get("reference_tokens") is not None
    or right.get("reference_tokens") is not None
  ):
    raise ValueError(f"{left['utt_id']}: incompatible explicit reference tokens")


def _rows(records: list[dict[str, Any]], protocol: str) -> list[dict[str, Any]]:
  result = []
  for record in records:
    reference = record["reference_ipa"]
    hypothesis = record["prediction_ipa"] or ""
    if record.get("reference_tokens") is not None:
      reference = " ".join(record["reference_tokens"])
    if record.get("prediction_phones") is not None:
      hypothesis = " ".join(record["prediction_phones"])
    metrics = utterance_metrics(reference, hypothesis, protocol)
    result.append({**record, **metrics})
  return result


def _language_macro(rows: list[dict[str, Any]], key: str) -> float | None:
  groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
  for row in rows:
    groups[row["language"]].append(row)
  values = [aggregate(group)["micro"][key] for group in groups.values()]
  values = [value for value in values if value is not None]
  return sum(values) / len(values) if values else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
  summary = aggregate(rows)
  summary["language_macro"] = {
    "per": _language_macro(rows, "per"),
    "pfer": _language_macro(rows, "pfer"),
  }
  summary["empty_prediction_rate"] = (
    sum(not row["hypothesis_tokens"] for row in rows) / len(rows) * 100
    if rows
    else None
  )
  summary["inference_failure_rate"] = (
    sum(bool(row.get("inference_error")) for row in rows) / len(rows) * 100
    if rows
    else None
  )
  summary["training_exposure"] = {
    status: sum(row.get("training_exposure", "unknown") == status for row in rows)
    for status in ("confirmed", "potential", "ruled_out", "unknown")
  }
  return summary


def compare_artifacts(
  artifacts: dict[str, dict[str, dict[str, Any]]],
  *,
  protocol: str = "phone_aware",
  bootstrap_repetitions: int = 2000,
  seed: int = 0,
) -> dict[str, Any]:
  names = sorted(artifacts)
  if len(names) < 2:
    raise ValueError("At least two model artifacts are required")
  intersection = set.intersection(*(set(artifacts[name]) for name in names))
  for utt_id in sorted(intersection):
    anchor = artifacts[names[0]][utt_id]
    for name in names[1:]:
      validate_pair(anchor, artifacts[name][utt_id])
  result: dict[str, Any] = {
    "protocol": protocol,
    "coverage": {name: len(artifacts[name]) for name in names},
    "model_identities": {
      name: [
        json.loads(value)
        for value in sorted(
          {
            json.dumps(
              {
                "model": row.get("model"),
                "model_revision": row.get("model_revision"),
                "checkpoint_sha256": row.get("checkpoint_sha256"),
              },
              sort_keys=True,
            )
            for row in artifacts[name].values()
          }
        )
      ]
      for name in names
    },
    "intersection_utterances": len(intersection),
    "matched_membership": all(
      set(artifacts[name]) == set(artifacts[names[0]]) for name in names[1:]
    ),
    "membership_exclusions": {
      name: sorted(set(artifacts[name]) - intersection) for name in names
    },
    "full_coverage": {},
    "intersection": {},
    "paired_differences": {},
  }
  rows_by_model: dict[str, list[dict[str, Any]]] = {}
  for name in names:
    result["full_coverage"][name] = summarize(
      _rows(list(artifacts[name].values()), protocol)
    )
    rows = _rows([artifacts[name][utt_id] for utt_id in sorted(intersection)], protocol)
    rows_by_model[name] = rows
    result["intersection"][name] = summarize(rows)

  def micro(key: str):
    def calculate(rows: list[dict[str, Any]]) -> float:
      value = aggregate(rows)["micro"][key]
      if value is None:
        raise ValueError(f"No comparable {key} denominator")
      return float(value)

    return calculate

  for index, left_name in enumerate(names):
    for right_name in names[index + 1 :]:
      pair = f"{left_name}-minus-{right_name}"
      cluster_field = "recording_id"
      if any(row.get(cluster_field) is None for row in rows_by_model[left_name]):
        cluster_field = "speaker_id"
      if any(row.get(cluster_field) is None for row in rows_by_model[left_name]):
        raise ValueError(
          "Paired bootstrap requires recording_id or speaker_id for every row"
        )
      left_rows, right_rows = rows_by_model[left_name], rows_by_model[right_name]
      mutual = [
        item
        for item, (left, right) in enumerate(
          zip(left_rows, right_rows, strict=True)
        )
        if left["fed"] is not None and right["fed"] is not None
      ]
      comparable = {
        "per": (left_rows, right_rows),
        "pfer": (
          [left_rows[item] for item in mutual],
          [right_rows[item] for item in mutual],
        ),
      }
      pair_report = {}
      for key, (left_values, right_values) in comparable.items():
        if not left_values:
          pair_report[key] = None
          continue
        difference = paired_bootstrap_difference(
          left_values,
          right_values,
          micro(key),
          cluster_field=cluster_field,
          repetitions=bootstrap_repetitions,
          seed=seed,
        )
        left_metric, right_metric = micro(key)(left_values), micro(key)(right_values)
        difference.update(
          {
            "left": left_metric,
            "right": right_metric,
            "absolute_error_reduction": right_metric - left_metric,
            "relative_error_reduction_percent": (
              100 * (right_metric - left_metric) / right_metric
              if right_metric
              else None
            ),
            "mutually_supported_utterances": len(left_values),
          }
        )
        pair_report[key] = difference
      pair_report["cluster_field"] = cluster_field
      result["paired_differences"][pair] = pair_report
  return result


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--artifact", action="append", required=True, help="NAME=predictions.jsonl"
  )
  parser.add_argument("--output", required=True)
  parser.add_argument("--protocol", default="phone_aware")
  parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  artifacts = {}
  for value in args.artifact:
    name, separator, path = value.partition("=")
    if not separator or not name or name in artifacts:
      raise ValueError("Each --artifact must be a unique NAME=PATH")
    artifacts[name] = load_artifact(path)
  report = compare_artifacts(
    artifacts,
    protocol=args.protocol,
    bootstrap_repetitions=args.bootstrap_repetitions,
    seed=args.seed,
  )
  atomic_write_json(args.output, report)
  print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
  main()
