"""Recompute phone and feature metrics from saved predictions without inference."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.artifacts import atomic_write_json, atomic_write_text, sha256_json
from src.datasets.manifest import audio_sha256
from src.evaluation.articulatory_errors import feature_error_analysis
from src.evaluation.ipa import segment_phones
from src.evaluation.metrics import aggregate, token_metrics, utterance_metrics


def _jsonl(path: Path) -> list[dict[str, Any]]:
  rows = []
  for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip():
      continue
    value = json.loads(line)
    if not isinstance(value, dict):
      raise ValueError(f"{path}:{line_number}: expected a JSON object")
    rows.append(value)
  return rows


def _row_lists(value: Any, path: tuple[str, ...] = ()):
  if isinstance(value, dict):
    for key, child in value.items():
      yield from _row_lists(child, (*path, str(key)))
  elif (
    isinstance(value, list)
    and value
    and all(isinstance(row, dict) for row in value)
    and all(
      "reference_tokens" in row
      and ("hypothesis_tokens" in row or "prediction_phones" in row)
      for row in value
    )
  ):
    yield "/".join(path) or "rows", value


def _prediction_source(path: str | Path) -> Path:
  source = Path(path).resolve()
  if not source.is_dir():
    return source
  candidates = [source / "evaluate.json", source / "predictions.jsonl"]
  selected = next((item for item in candidates if item.is_file()), None)
  if selected is not None:
    return selected
  summary = source / "evaluate_summary.json"
  detail = (
    " This run contains only evaluate_summary.json, which omits prediction "
    "rows; retrieve its original evaluate.json or predictions.jsonl."
    if summary.is_file()
    else ""
  )
  raise ValueError(f"No evaluate.json or predictions.jsonl in {source}.{detail}")


def load_groups(path: str | Path) -> dict[str, list[dict[str, Any]]]:
  """Load prediction JSONL or locate recoverable row arrays in evaluation JSON."""
  source = _prediction_source(path)
  if source.suffix == ".jsonl":
    rows = _jsonl(source)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
      groups[str(row.get("model") or row.get("experiment") or "predictions")].append(
        row
      )
    return dict(groups)
  value = json.loads(source.read_text(encoding="utf-8"))
  if isinstance(value, list):
    return {"predictions": value}
  groups = dict(_row_lists(value))
  if not groups:
    raise ValueError(
      "No recoverable prediction rows. Aggregate-only summaries cannot recover "
      "FED/PFER; supply the original predictions.jsonl or full evaluate.json."
    )
  return groups


def score_record(record: dict[str, Any], protocol: str) -> dict[str, Any]:
  reference_tokens = record.get("reference_tokens")
  prediction_tokens = record.get("hypothesis_tokens", record.get("prediction_phones"))
  if reference_tokens is not None:
    if not isinstance(reference_tokens, list):
      raise ValueError("reference_tokens must be a list")
    if prediction_tokens is None:
      prediction = record.get("processed_ipa", record.get("prediction_ipa", ""))
      prediction_tokens = segment_phones(prediction)
    if not isinstance(prediction_tokens, list):
      raise ValueError("hypothesis_tokens/prediction_phones must be a list")
    metrics = token_metrics(reference_tokens, prediction_tokens, features=True)
  else:
    reference = record.get("reference_ipa")
    prediction = record.get("processed_ipa", record.get("prediction_ipa"))
    if reference is None or prediction is None:
      raise ValueError("row lacks reference and prediction tokens/IPA")
    metrics = utterance_metrics(reference, prediction, protocol)
  return {
    **record,
    **metrics,
    "utt_id": str(record.get("utt_id") or record.get("recording_id") or ""),
  }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
  groups: dict[str, dict[str, list[dict[str, Any]]]] = {
    "language": defaultdict(list),
    "recording": defaultdict(list),
    "cohort": defaultdict(list),
  }
  for row in rows:
    groups["language"][str(row.get("language", "unknown"))].append(row)
    recording = row.get(
      "recording_id", row.get("recording_cluster", row.get("utt_id", "unknown"))
    )
    groups["recording"][str(recording)].append(row)
    groups["cohort"][str(row.get("cohort", "full_utterance"))].append(row)
  return {
    "overall": aggregate(rows),
    "per_language": {
      key: aggregate(value) for key, value in sorted(groups["language"].items())
    },
    "per_recording": {
      key: aggregate(value) for key, value in sorted(groups["recording"].items())
    },
    "per_cohort": {
      key: aggregate(value) for key, value in sorted(groups["cohort"].items())
    },
    "feature_errors": feature_error_analysis(
      [(row["reference_tokens"], row["hypothesis_tokens"]) for row in rows]
    ),
  }


def reevaluate(
  predictions: str | Path,
  output: str | Path,
  *,
  protocol: str = "phone_aware",
  experiments: list[str] | None = None,
) -> dict[str, Any]:
  source, destination = _prediction_source(predictions), Path(output).resolve()
  if destination.exists():
    raise FileExistsError(f"Use a new reevaluation directory: {destination}")
  groups = load_groups(source)
  if experiments:
    missing = sorted(set(experiments) - set(groups))
    if missing:
      raise ValueError(
        f"Requested experiments are absent: {missing}; available={sorted(groups)}"
      )
    groups = {name: groups[name] for name in experiments}
  destination.mkdir(parents=True)
  reports = {}
  index = []
  for name, records in sorted(groups.items()):
    rows = [score_record(record, protocol) for record in records]
    if not rows or any(not row["utt_id"] for row in rows):
      raise ValueError(f"{name}: prediction rows require stable utt_id values")
    if len({row["utt_id"] for row in rows}) != len(rows):
      raise ValueError(f"{name}: duplicate utt_id values")
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "predictions"
    relative = Path("rows") / f"{safe}.jsonl"
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    atomic_write_text(destination / relative, text)
    reports[name] = summarize(rows)
    index.append({"name": name, "rows": str(relative), "utterances": len(rows)})
  report = {
    "schema": "acousticxeus-offline-reevaluation-v1",
    "source": str(source),
    "source_sha256": audio_sha256(source),
    "protocol": protocol,
    "configuration_fingerprint": sha256_json(
      {"schema": "acousticxeus-offline-reevaluation-v1", "protocol": protocol}
    ),
    "groups": reports,
    "row_artifacts": index,
    "limitations": [
      "Metrics require retained reference and prediction tokens or IPA.",
      "Aggregate-only historical summaries cannot recover feature metrics.",
      "No backbone, prediction head, calibration, or model selection is executed.",
    ],
  }
  atomic_write_json(destination / "metrics.json", report)
  stream = io.StringIO()
  fields = (
    "experiment",
    "utterances",
    "reference_phones",
    "feature_scored_utterances",
    "feature_scored_reference_phones",
    "micro_per",
    "micro_pfer",
    "micro_fed",
    "substitution_rate",
    "insertion_rate",
    "deletion_rate",
  )
  writer = csv.DictWriter(stream, fieldnames=fields)
  writer.writeheader()
  markdown = [
    "# Offline phonetic reevaluation",
    "",
    f"Source: `{source}`",
    "",
    "| Experiment | Utterances | Feature-scored | PER | PFER | FED |",
    "|---|---:|---:|---:|---:|---:|",
  ]
  for name, summary in sorted(reports.items()):
    overall = summary["overall"]
    micro = overall["micro"]
    writer.writerow(
      {
        "experiment": name,
        "utterances": overall["utterances"],
        "reference_phones": overall["reference_phones"],
        "feature_scored_utterances": overall["feature_metric_utterances"],
        "feature_scored_reference_phones": overall[
          "feature_metric_reference_phones"
        ],
        "micro_per": micro["per"],
        "micro_pfer": micro["pfer"],
        "micro_fed": micro["fed"],
        "substitution_rate": micro["substitution_rate"],
        "insertion_rate": micro["insertion_rate"],
        "deletion_rate": micro["deletion_rate"],
      }
    )
    values = [micro[key] for key in ("per", "pfer", "fed")]
    rendered = ["unavailable" if value is None else f"{value:.4f}" for value in values]
    markdown.append(
      f"| {name} | {overall['utterances']} | "
      f"{overall['feature_metric_utterances']} | "
      f"{rendered[0]} | {rendered[1]} | {rendered[2]} |"
    )
  atomic_write_text(destination / "summary.csv", stream.getvalue())
  atomic_write_text(destination / "comparison.md", "\n".join(markdown) + "\n")
  return report


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--predictions", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument(
    "--protocol", choices=("phone_aware", "upstream_compatible"), default="phone_aware"
  )
  parser.add_argument(
    "--experiment",
    action="append",
    help="Select one or more experiment groups; omit to score every compatible group",
  )
  args = parser.parse_args()
  print(
    json.dumps(
      reevaluate(
        args.predictions,
        args.output,
        protocol=args.protocol,
        experiments=args.experiment,
      ),
      ensure_ascii=False,
      indent=2,
    )
  )


if __name__ == "__main__":
  main()
