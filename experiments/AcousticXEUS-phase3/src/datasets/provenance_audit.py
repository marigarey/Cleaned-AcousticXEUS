"""Conservative overlap audit for training and evaluation provenance catalogs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.artifacts import atomic_write_json

IDENTITY_LEVELS = ("corpus", "language", "speaker", "recording", "utterance")


def _read(path: str | Path) -> list[dict[str, Any]]:
  value = json.loads(Path(path).read_text(encoding="utf-8"))
  if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
    raise ValueError("Provenance catalogs must be JSON arrays of objects")
  return value


def _evidence(
  train: dict[str, Any], evaluation: dict[str, Any]
) -> tuple[str, str, list[str]]:
  matches = []
  if train.get("audio_sha256") and train["audio_sha256"] == evaluation.get(
    "audio_sha256"
  ):
    matches.append("audio_sha256")
    if train.get("clip_start_sec") == evaluation.get("clip_start_sec") and train.get(
      "clip_end_sec"
    ) == evaluation.get("clip_end_sec"):
      return "confirmed", "utterance", matches + ["clip_boundaries"]
    return "confirmed", "recording", matches
  for level, field in (
    ("utterance", "utterance_id"),
    ("recording", "recording_id"),
    ("speaker", "speaker_id"),
    ("language", "language"),
    ("corpus", "corpus"),
  ):
    if train.get(field) and train[field] == evaluation.get(field):
      matches.append(field)
      return "potential", level, matches
  if (
    train.get("corpus")
    and evaluation.get("corpus")
    and train["corpus"] != evaluation["corpus"]
  ):
    return "ruled_out", "corpus", ["different documented corpus"]
  return "unknown", "corpus", []


def audit(
  training: list[dict[str, Any]], evaluation: list[dict[str, Any]]
) -> dict[str, Any]:
  findings = []
  rank = {"confirmed": 3, "potential": 2, "unknown": 1, "ruled_out": 0}
  for eval_row in evaluation:
    candidates = [_evidence(train_row, eval_row) for train_row in training]
    status, level, evidence = (
      max(candidates, key=lambda item: rank[item[0]])
      if candidates
      else (
        "unknown",
        "corpus",
        [],
      )
    )
    findings.append(
      {
        "evaluation_identity": eval_row,
        "status": status,
        "maximum_overlap_level": level,
        "evidence": evidence,
      }
    )
  counts = {status: sum(row["status"] == status for row in findings) for status in rank}
  return {
    "training_catalog_entries": len(training),
    "evaluation_catalog_entries": len(evaluation),
    "status_counts": counts,
    "findings": findings,
    "methodological_note": (
      "Absence of documented overlap is not evidence that an evaluation item "
      "was unseen. "
      "Unknown training membership remains unknown."
    ),
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--training-catalog", required=True)
  parser.add_argument("--evaluation-catalog", required=True)
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  atomic_write_json(
    args.output, audit(_read(args.training_catalog), _read(args.evaluation_catalog))
  )


if __name__ == "__main__":
  main()
