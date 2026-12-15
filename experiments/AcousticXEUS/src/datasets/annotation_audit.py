"""Evidence-based audit of missing evaluation references."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from typing import Any

from src.artifacts import atomic_write_json
from src.datasets.manifest import ManifestRecord, load_manifest
from src.evaluation.ipa import segment_phones, unsupported_phones

CATEGORIES = (
  "missing_source_annotation",
  "unsupported_ipa_symbol",
  "ambiguous_phone_granularity",
  "unsupported_transcription_convention",
  "nonphonetic_annotation",
  "invalid_or_incomplete_interval",
  "harmonization_failure",
  "other_verified_cause",
  "unknown_cause",
)


def classify_missing(record: ManifestRecord) -> tuple[str, list[str]]:
  evidence: list[str] = []
  if record.source_annotation is None and not record.original_phone_tokens:
    return "missing_source_annotation", evidence
  if record.annotation_type and record.annotation_type not in {
    "phonetic_transcription",
    "phonemic_transcription",
    "phone_intervals",
  }:
    return "nonphonetic_annotation", [f"annotation_type={record.annotation_type}"]
  if record.phone_intervals is not None and any(
    item.get("start_sec") is None
    or item.get("end_sec") is None
    or item["end_sec"] <= item["start_sec"]
    for item in record.phone_intervals
  ):
    return "invalid_or_incomplete_interval", ["invalid phone interval"]
  provenance = (record.annotation_provenance or "").lower()
  if "harmon" in provenance and ("fail" in provenance or "error" in provenance):
    return "harmonization_failure", [record.annotation_provenance or ""]
  source = record.source_annotation or " ".join(record.original_phone_tokens or [])
  tokens = segment_phones(source)
  unsupported = unsupported_phones(tokens)
  if unsupported:
    return "unsupported_ipa_symbol", unsupported
  if not tokens:
    return "unsupported_transcription_convention", [source]
  if record.annotation_type == "phonemic_transcription":
    return "ambiguous_phone_granularity", ["source explicitly marked phonemic"]
  return "unknown_cause", evidence


def audit(records: list[ManifestRecord]) -> dict[str, Any]:
  totals = Counter()
  seconds = Counter()
  groups: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
  symbols = Counter()
  details = []
  for record in records:
    labelled = record.reference_ipa is not None
    category, evidence = ("labelled", []) if labelled else classify_missing(record)
    totals[category] += 1
    seconds[category] += record.duration_sec or 0.0
    values = {
      "dataset": record.dataset,
      "language": record.language,
      "speaker": record.speaker_id or "unknown",
      "recording": record.recording_id or "unknown",
      "annotation_type": record.annotation_type or "unknown",
    }
    for dimension, value in values.items():
      groups[dimension][(value, category)] += 1
    symbols.update(evidence if category == "unsupported_ipa_symbol" else [])
    if not labelled:
      details.append(
        {"utt_id": record.utt_id, "category": category, "evidence": evidence, **values}
      )
  total_seconds = sum(seconds.values())
  labelled_seconds = seconds["labelled"]
  return {
    "utterances": len(records),
    "labelled_utterances": totals["labelled"],
    "annotation_coverage_utterances": totals["labelled"] / len(records)
    if records
    else None,
    "duration_seconds": total_seconds,
    "labelled_duration_seconds": labelled_seconds,
    "annotation_coverage_duration": labelled_seconds / total_seconds
    if total_seconds
    else None,
    "categories": {
      category: totals[category] for category in ("labelled", *CATEGORIES)
    },
    "category_duration_seconds": {
      category: seconds[category] for category in ("labelled", *CATEGORIES)
    },
    "unsupported_symbols": dict(sorted(symbols.items())),
    "groups": {
      dimension: [
        {dimension: value, "category": category, "utterances": count}
        for (value, category), count in sorted(counts.items())
      ]
      for dimension, counts in groups.items()
    },
    "missing_details": details,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--manifest", required=True)
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  report = audit(load_manifest(args.manifest, validate_paths=False))
  atomic_write_json(args.output, report)
  print(json.dumps(report["categories"], indent=2, sort_keys=True))


if __name__ == "__main__":
  main()
