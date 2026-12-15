"""Compare any two identity-matched prediction artifacts with cluster bootstrap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.artifacts import atomic_write_json, sha256_json
from src.datasets.manifest import audio_sha256
from src.evaluation.metrics import aggregate
from src.evaluation.reevaluate import score_record
from src.evaluation.statistical_tests import paired_bootstrap_difference


def _rows(path: str | Path) -> dict[str, dict[str, Any]]:
  result = {}
  for line_number, line in enumerate(
    Path(path).read_text(encoding="utf-8").splitlines(), 1
  ):
    if not line.strip():
      continue
    row = score_record(json.loads(line), "phone_aware")
    key = row.get("utt_id")
    if not key or key in result:
      raise ValueError(f"{path}:{line_number}: missing or duplicate utt_id")
    result[key] = row
  if not result:
    raise ValueError(f"Empty prediction artifact: {path}")
  return result


def _validate(left: dict[str, Any], right: dict[str, Any]) -> None:
  for field in (
    "reference_tokens",
    "language",
    "cohort",
    "recording_id",
    "recording_cluster",
    "audio_sha256",
  ):
    if field in left and field in right and left[field] != right[field]:
      raise ValueError(f"{left['utt_id']}: incompatible paired field {field!r}")


def _metric(key: str):
  def calculate(rows: list[dict[str, Any]]) -> float:
    value = aggregate(rows)["micro"][key]
    if value is None:
      raise ValueError(f"No supported {key} denominator")
    return float(value)

  return calculate


def _effect(
  left: list[dict[str, Any]],
  right: list[dict[str, Any]],
  key: str,
  cluster_field: str,
  repetitions: int,
  seed: int,
) -> dict[str, Any]:
  result = paired_bootstrap_difference(
    left,
    right,
    _metric(key),
    cluster_field=cluster_field,
    repetitions=repetitions,
    seed=seed,
  )
  left_value, right_value = _metric(key)(left), _metric(key)(right)
  result.update(
    {
      "left": left_value,
      "right": right_value,
      "absolute_error_reduction": right_value - left_value,
      "relative_error_reduction_percent": (
        100 * (right_value - left_value) / right_value if right_value else None
      ),
    }
  )
  return result


def compare(
  left_path: str | Path,
  right_path: str | Path,
  *,
  left_name: str,
  right_name: str,
  repetitions: int = 2000,
  seed: int = 0,
  cohort: str | None = None,
) -> dict[str, Any]:
  left_artifact, right_artifact = _rows(left_path), _rows(right_path)
  left_ids, right_ids = set(left_artifact), set(right_artifact)
  if left_ids != right_ids:
    raise ValueError(
      "Matched comparison requires identical membership: "
      f"left_only={sorted(left_ids - right_ids)[:5]}, "
      f"right_only={sorted(right_ids - left_ids)[:5]}"
    )
  ids = sorted(left_ids)
  for key in ids:
    _validate(left_artifact[key], right_artifact[key])
  if cohort is not None:
    ids = [key for key in ids if str(left_artifact[key].get("cohort")) == cohort]
    if not ids:
      raise ValueError(f"No matched rows belong to cohort {cohort!r}")
  left = [left_artifact[key] for key in ids]
  right = [right_artifact[key] for key in ids]
  cluster_field = next(
    (
      field
      for field in ("recording_id", "recording_cluster", "speaker_id")
      if all(row.get(field) is not None for row in left + right)
    ),
    None,
  )
  if cluster_field is None:
    raise ValueError("Paired comparison requires recording_id/cluster or speaker_id")
  mutual_ids = [
    key
    for key in ids
    if left_artifact[key]["fed"] is not None
    and right_artifact[key]["fed"] is not None
  ]
  left_features = [left_artifact[key] for key in mutual_ids]
  right_features = [right_artifact[key] for key in mutual_ids]
  effects = {
    key: _effect(left, right, key, cluster_field, repetitions, seed + offset)
    for offset, key in enumerate(
      ("per", "substitution_rate", "insertion_rate", "deletion_rate")
    )
  }
  if mutual_ids:
    for offset, key in enumerate(("pfer", "fed"), 4):
      effects[key] = _effect(
        left_features,
        right_features,
        key,
        cluster_field,
        repetitions,
        seed + offset,
      )
  else:
    effects["pfer"] = None
    effects["fed"] = None
  cluster_count = len({str(row[cluster_field]) for row in left})
  return {
    "schema": "acousticxeus-paired-comparison-v1",
    "left": left_name,
    "right": right_name,
    "left_sha256": audio_sha256(left_path),
    "right_sha256": audio_sha256(right_path),
    "configuration_fingerprint": sha256_json(
      {
        "schema": "acousticxeus-paired-comparison-v1",
        "left": left_name,
        "right": right_name,
        "repetitions": repetitions,
        "seed": seed,
        "cohort": cohort,
      }
    ),
    "membership_verified": True,
    "utterances": len(ids),
    "cohort": cohort or "all",
    "cluster_field": cluster_field,
    "independent_recording_clusters": cluster_count,
    "cluster_warning": (
      "Fewer than 20 independent clusters; confidence intervals may be unstable."
      if cluster_count < 20
      else None
    ),
    "mutually_feature_supported_utterances": len(mutual_ids),
    "feature_comparison_scope": "intersection with FED available in both systems",
    "effects": effects,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--left", required=True)
  parser.add_argument("--right", required=True)
  parser.add_argument("--left-name", required=True)
  parser.add_argument("--right-name", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument(
    "--cohort",
    help="Restrict an identity-matched artifact to full_utterance, known_span, etc.",
  )
  args = parser.parse_args()
  output = Path(args.output)
  if output.exists():
    raise FileExistsError(f"Use a new paired-comparison output: {output}")
  report = compare(
    args.left,
    args.right,
    left_name=args.left_name,
    right_name=args.right_name,
    repetitions=args.bootstrap_repetitions,
    seed=args.seed,
    cohort=args.cohort,
  )
  atomic_write_json(output, report)
  print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
  main()
