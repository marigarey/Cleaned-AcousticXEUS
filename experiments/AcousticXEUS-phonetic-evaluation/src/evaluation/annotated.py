"""Evaluate timed phones only inside explicitly known manual-reference spans."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.artifacts import atomic_write_json, sha256_json
from src.datasets.manifest import audio_sha256
from src.datasets.partial_reference import read_rows
from src.evaluation.articulatory_errors import feature_error_analysis
from src.evaluation.ipa import phone_aware_normalize, segment_phones
from src.evaluation.metrics import aggregate, token_metrics


def _reference_tokens(interval: dict[str, Any]) -> list[str] | None:
  kind = str(interval.get("kind", "known")).casefold()
  if kind in {"unknown", "uncertain", "unscored"}:
    return None
  tokens = interval.get("reference_tokens")
  if tokens is None and interval.get("reference_ipa") is not None:
    tokens = segment_phones(interval["reference_ipa"])
  if tokens is None and interval.get("phone") is not None:
    tokens = [interval["phone"]]
  if not isinstance(tokens, list) or not tokens:
    raise ValueError("Known intervals require phone/reference_tokens/reference_ipa")
  if any(not isinstance(token, str) or not token for token in tokens):
    raise ValueError("Reference phones must be nonempty strings")
  return [phone_aware_normalize(token) for token in tokens]


def _validate_intervals(row: dict[str, Any]) -> list[dict[str, Any]]:
  duration = float(row["duration_sec"])
  previous = 0.0
  intervals = []
  for interval in row.get("intervals", []):
    start, end = float(interval["start_sec"]), float(interval["end_sec"])
    if not 0 <= start < end <= duration or start < previous:
      raise ValueError("Reference intervals must be ordered, disjoint, and in range")
    intervals.append({**interval, "start_sec": start, "end_sec": end})
    previous = end
  if not intervals:
    raise ValueError("Each recording requires reference intervals")
  return intervals


def evaluate_annotations(
  annotations_path: str | Path, predictions_path: str | Path
) -> dict[str, Any]:
  annotations, predictions = read_rows(annotations_path), read_rows(predictions_path)
  if annotations.keys() != predictions.keys():
    raise ValueError("Annotation and prediction membership must match exactly")
  rows, details = [], []
  diagnostics = Counter()
  confidence = []
  for utt_id, annotation in annotations.items():
    prediction = predictions[utt_id]
    expected_hash = annotation.get("audio_sha256")
    if expected_hash and prediction.get("audio_sha256") != expected_hash:
      raise ValueError(f"{utt_id}: audio fingerprint mismatch")
    intervals = _validate_intervals(annotation)
    known = []
    for interval_index, interval in enumerate(intervals):
      tokens = _reference_tokens(interval)
      if tokens is None:
        diagnostics["excluded_unknown_or_uncertain_intervals"] += 1
        continue
      known.append((interval_index, interval, tokens, []))
    for item in prediction.get("prediction_intervals", []):
      left, right = float(item["start_sec"]), float(item["end_sec"])
      token = item.get("phone")
      if not isinstance(token, str) or not token or not left < right:
        raise ValueError("prediction_intervals require valid times and phone values")
      contained = [
        entry
        for entry in known
        if entry[1]["start_sec"] <= left and right <= entry[1]["end_sec"]
      ]
      if len(contained) == 1:
        contained[0][3].append(phone_aware_normalize(token))
        diagnostics["included_predictions"] += 1
      elif any(
        left < entry[1]["end_sec"] and entry[1]["start_sec"] < right
        for entry in known
      ):
        diagnostics["excluded_boundary_crossing_predictions"] += 1
      else:
        diagnostics["excluded_unknown_or_unannotated_predictions"] += 1
    for index, interval, reference, hypothesis in known:
      metrics = token_metrics(reference, hypothesis, features=True)
      row = {
        **metrics,
        "utt_id": f"{utt_id}::interval-{index}",
        "recording_id": annotation.get("recording_id", utt_id),
        "speaker_id": annotation.get("speaker_id"),
        "language": annotation.get("language", "unknown"),
      }
      rows.append(row)
      details.append(
        {
          "utt_id": utt_id,
          "interval_index": index,
          "start_sec": interval["start_sec"],
          "end_sec": interval["end_sec"],
          "annotation_confidence": interval.get(
            "annotation_confidence", annotation.get("annotation_confidence")
          ),
          **metrics,
        }
      )
      if details[-1]["annotation_confidence"] is not None:
        confidence.append(float(details[-1]["annotation_confidence"]))
  languages: dict[str, list[dict[str, Any]]] = defaultdict(list)
  recordings: dict[str, list[dict[str, Any]]] = defaultdict(list)
  for row in rows:
    languages[row["language"]].append(row)
    recordings[row["recording_id"]].append(row)
  return {
    "schema": "acousticxeus-manual-known-span-evaluation-v1",
    "annotations_sha256": audio_sha256(annotations_path),
    "predictions_sha256": audio_sha256(predictions_path),
    "configuration_fingerprint": sha256_json(
      {
        "schema": "acousticxeus-manual-known-span-evaluation-v1",
        "boundary_assignment": "strict_containment",
        "unknown_reference_policy": "exclude",
      }
    ),
    "definition": (
      "Predictions wholly contained in each known interval are scored. Unknown, "
      "uncertain, unscored, and boundary-crossing regions are excluded, not errors."
    ),
    "known_intervals": len(rows),
    "overall": aggregate(rows),
    "per_language": {
      key: aggregate(value) for key, value in sorted(languages.items())
    },
    "per_recording": {
      key: aggregate(value) for key, value in sorted(recordings.items())
    },
    "feature_errors": feature_error_analysis(
      [(row["reference_tokens"], row["hypothesis_tokens"]) for row in rows]
    ),
    "diagnostics": dict(diagnostics),
    "annotation_confidence": {
      "reported_intervals": len(confidence),
      "mean": sum(confidence) / len(confidence) if confidence else None,
    },
    "per_interval": details,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--annotations", required=True)
  parser.add_argument("--predictions", required=True)
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  output = Path(args.output)
  if output.exists():
    raise FileExistsError(f"Use a new annotated-evaluation output: {output}")
  report = evaluate_annotations(args.annotations, args.predictions)
  atomic_write_json(output, report)
  print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
  main()
