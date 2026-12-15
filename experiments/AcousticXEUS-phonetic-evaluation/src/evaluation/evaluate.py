"""Evaluate predictions under separate upstream and phone-aware protocols."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .articulatory_errors import feature_error_analysis
from .metrics import aggregate, utterance_metrics


def _read_predictions(path: Path) -> list[dict[str, Any]]:
  records, seen = [], set()
  for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip():
      continue
    value = json.loads(line)
    utt_id = value.get("utt_id")
    if not utt_id or utt_id in seen:
      raise ValueError(f"{path}:{line_number}: missing or duplicate utt_id {utt_id!r}")
    seen.add(utt_id)
    if value.get("error") is None and value.get("reference_ipa") is not None:
      records.append(value)
  return records


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
  if not rows:
    path.write_text("", encoding="utf-8")
    return
  fieldnames = list(rows[0])
  with path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)


def evaluate_predictions(predictions: Path, output: Path) -> dict[str, Any]:
  output.mkdir(parents=True, exist_ok=True)
  records = _read_predictions(predictions)
  all_metrics: dict[str, Any] = {}
  utterance_csv: list[dict[str, Any]] = []
  group_csv: list[dict[str, Any]] = []
  for protocol in ("upstream_compatible", "phone_aware"):
    rows = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    datasets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    languages: dict[str, list[dict[str, Any]]] = defaultdict(list)
    recordings: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
      prediction = record.get("processed_ipa", record.get("prediction_ipa"))
      if prediction is None:
        raise ValueError(f"{record['utt_id']}: missing processed_ipa or prediction_ipa")
      metrics = utterance_metrics(record["reference_ipa"], prediction, protocol)
      row = {
        "utt_id": record["utt_id"],
        "dataset": record["dataset"],
        "language": record["language"],
        **metrics,
      }
      rows.append(row)
      groups[(record["dataset"], record["language"])].append(row)
      datasets[record["dataset"]].append(row)
      languages[record["language"]].append(row)
      recording = record.get("recording_id", record.get("speaker_id", record["utt_id"]))
      recordings[str(recording)].append(row)
      utterance_csv.append(
        {
          key: json.dumps(value, ensure_ascii=False)
          if isinstance(value, list)
          else value
          for key, value in row.items()
          if key not in {"reference_tokens", "hypothesis_tokens"}
        }
      )
    by_dataset = {key: aggregate(value) for key, value in sorted(datasets.items())}
    by_language = {key: aggregate(value) for key, value in sorted(languages.items())}
    by_recording = {
      key: aggregate(value) for key, value in sorted(recordings.items())
    }
    by_pair = {
      f"{dataset}::{language}": aggregate(value)
      for (dataset, language), value in sorted(groups.items())
    }
    all_metrics[protocol] = {
      "overall": aggregate(rows),
      "per_dataset": by_dataset,
      "per_language": by_language,
      "per_recording": by_recording,
      "per_dataset_language": by_pair,
      "feature_errors": feature_error_analysis(
        [(row["reference_tokens"], row["hypothesis_tokens"]) for row in rows]
      ),
    }
    for language, summary in by_language.items():
      group_csv.append(
        {
          "protocol": protocol,
          "language": language,
          "utterances": summary["utterances"],
          **{f"micro_{key}": value for key, value in summary["micro"].items()},
          **{f"macro_{key}": value for key, value in summary["macro"].items()},
        }
      )
  (output / "metrics.json").write_text(
    json.dumps(all_metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
  )
  _write_csv(output / "per_utterance_metrics.csv", utterance_csv)
  _write_csv(output / "per_language_metrics.csv", group_csv)
  return all_metrics


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--predictions", required=True)
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  metrics = evaluate_predictions(Path(args.predictions), Path(args.output))
  print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
  main()
