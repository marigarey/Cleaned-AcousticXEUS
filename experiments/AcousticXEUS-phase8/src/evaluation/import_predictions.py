"""Import external predictions into the strict Phase 2 comparison schema."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.artifacts import atomic_write_json, atomic_write_text
from src.datasets.manifest import audio_sha256, load_manifest
from src.evaluation.ipa import segment_phones


def _predictions(path: str | Path, id_field: str) -> dict[str, dict[str, Any]]:
  result = {}
  for line_number, line in enumerate(
    Path(path).read_text(encoding="utf-8").splitlines(), 1
  ):
    if not line.strip():
      continue
    value = json.loads(line)
    utt_id = value.get(id_field)
    if not utt_id or utt_id in result:
      raise ValueError(f"{path}:{line_number}: missing or duplicate {id_field}")
    result[utt_id] = value
  return result


def import_predictions(
  manifest: str | Path,
  predictions: str | Path,
  *,
  model: str,
  prediction_field: str,
  id_field: str = "utt_id",
  normalization_protocol: str = "phone_aware",
  metric_protocol: str = "phone_aware",
  training_exposure: str = "unknown",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
  if training_exposure not in {"confirmed", "potential", "ruled_out", "unknown"}:
    raise ValueError(
      "training_exposure must be confirmed, potential, ruled_out, or unknown"
    )
  source = _predictions(predictions, id_field)
  records, missing = [], []
  manifest_records = load_manifest(manifest)
  manifest_ids = {record.utt_id for record in manifest_records}
  extra = sorted(set(source) - manifest_ids)
  if extra:
    raise ValueError(f"Predictions contain IDs outside the manifest: {extra[:10]}")
  for record in manifest_records:
    prediction = source.get(record.utt_id)
    if prediction is None:
      missing.append(record.utt_id)
      continue
    if record.duration_sec is None or record.reference_ipa is None:
      raise ValueError(
        f"{record.utt_id}: comparison requires duration and evaluation reference"
      )
    audio_path = Path(record.audio_path).expanduser()
    if not audio_path.is_absolute():
      audio_path = Path(manifest).parent / audio_path
    source_hash = audio_sha256(audio_path)
    if record.audio_sha256 is not None and record.audio_sha256 != source_hash:
      raise ValueError(f"{record.utt_id}: manifest audio fingerprint is stale")
    supplied_hash = prediction.get("audio_sha256")
    if supplied_hash is None:
      raise ValueError(
        f"{record.utt_id}: external prediction must hash the actual audio consumed"
      )
    if supplied_hash != source_hash:
      raise ValueError(
        f"{record.utt_id}: external audio fingerprint does not match manifest"
      )
    predicted = prediction.get(prediction_field)
    error = prediction.get("error", prediction.get("inference_error"))
    if predicted is None and error is None:
      raise ValueError(f"{record.utt_id}: missing {prediction_field!r} and error")
    prediction_tokens = prediction.get("prediction_phones")
    if isinstance(predicted, list):
      prediction_tokens = predicted
      predicted = " ".join(predicted)
    if prediction_tokens is not None and (
      not isinstance(prediction_tokens, list)
      or not all(
        isinstance(token, str) and token and not any(char.isspace() for char in token)
        for token in prediction_tokens
      )
    ):
      raise ValueError(f"{record.utt_id}: invalid explicit prediction phone tokens")
    reference_tokens = record.original_phone_tokens or segment_phones(
      record.reference_ipa
    )
    records.append(
      {
        "utt_id": record.utt_id,
        "model": model,
        "model_revision": prediction.get("model_revision"),
        "checkpoint": prediction.get("checkpoint"),
        "checkpoint_sha256": prediction.get("checkpoint_sha256"),
        "prediction_ipa": predicted,
        "prediction_phones": prediction_tokens,
        "raw_prediction": prediction.get("raw_prediction"),
        "inference_error": error,
        "audio_sha256": source_hash,
        "clip_start_sec": record.clip_start_sec or 0.0,
        "clip_end_sec": record.clip_end_sec or record.duration_sec,
        "audio_duration_sec": record.duration_sec,
        "reference_ipa": record.reference_ipa,
        "reference_tokens": reference_tokens,
        "dataset": record.dataset,
        "split": record.split,
        "language": record.language,
        "speaker_id": record.speaker_id,
        "recording_id": record.recording_id or record.utt_id,
        "normalization_protocol": normalization_protocol,
        "metric_protocol": metric_protocol,
        "training_exposure": training_exposure,
        "inference_latency_sec": prediction.get("inference_latency_sec"),
        "decoding_config": prediction.get("decoding_config", {}),
      }
    )
  report = {
    "model": model,
    "manifest_utterances": len(manifest_records),
    "imported_utterances": len(records),
    "missing_prediction_ids": missing,
    "full_coverage": not missing,
    "training_exposure": training_exposure,
  }
  return records, report


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--manifest", required=True)
  parser.add_argument("--predictions", required=True)
  parser.add_argument("--model", required=True)
  parser.add_argument("--prediction-field", required=True)
  parser.add_argument("--id-field", default="utt_id")
  parser.add_argument("--normalization-protocol", default="phone_aware")
  parser.add_argument("--metric-protocol", default="phone_aware")
  parser.add_argument(
    "--training-exposure",
    default="unknown",
    choices=("confirmed", "potential", "ruled_out", "unknown"),
  )
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  rows, report = import_predictions(
    args.manifest,
    args.predictions,
    model=args.model,
    prediction_field=args.prediction_field,
    id_field=args.id_field,
    normalization_protocol=args.normalization_protocol,
    metric_protocol=args.metric_protocol,
    training_exposure=args.training_exposure,
  )
  output = Path(args.output)
  atomic_write_text(
    output,
    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
  )
  atomic_write_json(output.with_suffix(".import.json"), report)


if __name__ == "__main__":
  main()
