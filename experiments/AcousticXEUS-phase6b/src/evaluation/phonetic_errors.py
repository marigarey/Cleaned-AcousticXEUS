"""Phone-level alignments, confusion matrices, and frequency-normalized errors."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.artifacts import atomic_write_json, atomic_write_text
from src.evaluation.alignment import align_phones
from src.evaluation.articulatory_errors import articulatory_confusions, describe_phone
from src.evaluation.ipa import segment_phones


def analyze(records: list[dict[str, Any]]) -> dict[str, Any]:
  reference_count, prediction_count, true_positive = Counter(), Counter(), Counter()
  confusion: Counter[tuple[str, str]] = Counter()
  substitutions: list[tuple[str, str]] = []
  alignments = []
  by_language: dict[str, Counter[str]] = defaultdict(Counter)
  for record in records:
    reference = segment_phones(record["reference_ipa"])
    prediction = segment_phones(record["prediction_ipa"])
    reference_count.update(reference)
    prediction_count.update(prediction)
    steps = align_phones(reference, prediction)
    for step in steps:
      language = by_language[record["language"]]
      language["reference_phones"] += int(step.reference_phone is not None)
      if step.operation == "match":
        true_positive[step.reference_phone] += 1
      elif step.operation == "substitution":
        confusion[(step.reference_phone, step.predicted_phone)] += 1
        substitutions.append((step.reference_phone, step.predicted_phone))
        language["substitutions"] += 1
      elif step.operation == "deletion":
        confusion[(step.reference_phone, "<deletion>")] += 1
        language["deletions"] += 1
      else:
        confusion[("<insertion>", step.predicted_phone)] += 1
        language["insertions"] += 1
    alignments.append(
      {
        "utt_id": record["utt_id"],
        "language": record["language"],
        "speaker_id": record.get("speaker_id"),
        "recording_id": record.get("recording_id"),
        "audio_duration_sec": record.get("audio_duration_sec"),
        "phone_intervals": record.get("phone_intervals"),
        "model_confidence": record.get("model_confidence"),
        "audio_sha256": record.get("audio_sha256"),
        "reference_tokens": reference,
        "prediction_tokens": prediction,
        "alignment": [step.to_dict() for step in steps],
      }
    )
  phones = sorted(reference_count.keys() | prediction_count.keys())
  per_phone = {}
  for phone in phones:
    tp = true_positive[phone]
    precision = tp / prediction_count[phone] if prediction_count[phone] else None
    recall = tp / reference_count[phone] if reference_count[phone] else None
    per_phone[phone] = {
      "reference_count": reference_count[phone],
      "prediction_count": prediction_count[phone],
      "true_positive": tp,
      "precision": precision,
      "recall": recall,
      "f1": 2 * precision * recall / (precision + recall)
      if precision is not None and recall is not None and precision + recall
      else None,
      "error_rate": (reference_count[phone] - tp) / reference_count[phone]
      if reference_count[phone]
      else None,
      "articulatory_class": describe_phone(phone),
      "rare": reference_count[phone] < 20,
    }
  language_rows = {}
  for language, values in sorted(by_language.items()):
    errors = values["substitutions"] + values["insertions"] + values["deletions"]
    language_rows[language] = {
      **values,
      "per": errors / values["reference_phones"] * 100
      if values["reference_phones"]
      else None,
    }
  return {
    "utterances": len(records),
    "alignments": alignments,
    "confusion_matrix": [
      {"reference": left, "prediction": right, "count": count}
      for (left, right), count in sorted(
        confusion.items(), key=lambda item: (-item[1], item[0])
      )
    ],
    "per_phone": per_phone,
    "per_language": language_rows,
    "articulatory": articulatory_confusions(substitutions),
  }


def _read(path: Path) -> list[dict[str, Any]]:
  rows = []
  for line in path.read_text(encoding="utf-8").splitlines():
    if line.strip():
      row = json.loads(line)
      if row.get("reference_ipa") is not None and row.get("prediction_ipa") is not None:
        rows.append(row)
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--predictions", required=True)
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  output = Path(args.output)
  output.mkdir(parents=True, exist_ok=True)
  report = analyze(_read(Path(args.predictions)))
  alignments = report.pop("alignments")
  atomic_write_json(output / "phone_errors.json", report)
  atomic_write_text(
    output / "alignments.jsonl",
    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in alignments),
  )


if __name__ == "__main__":
  main()
