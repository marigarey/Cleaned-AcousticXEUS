"""Resumable manifest inference with incremental JSONL output."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from src.audio import load_audio
from src.config import configure_caches, file_sha256, load_config
from src.datasets.manifest import load_manifest
from src.experiment import prepare_experiment
from src.inference.records import PredictionRecord
from src.models.phoneticxeus import MODEL_ID, MODEL_REVISION, recognizer_from_config


def completed_ids(path: Path) -> set[str]:
  completed: set[str] = set()
  seen: set[str] = set()
  for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip():
      continue
    try:
      record = json.loads(line)
    except json.JSONDecodeError as exc:
      raise RuntimeError(f"{path}:{line_number}: corrupt JSONL: {exc}") from exc
    utt_id = record.get("utt_id")
    if not utt_id or utt_id in seen:
      raise RuntimeError(
        f"{path}:{line_number}: missing or duplicate utt_id {utt_id!r}"
      )
    seen.add(utt_id)
    if record.get("error") is None:
      completed.add(utt_id)
  return completed


def _append(handle, record: PredictionRecord) -> None:
  handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
  handle.flush()
  os.fsync(handle.fileno())


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--manifest", required=True)
  parser.add_argument("--config", required=True)
  parser.add_argument("--output", required=True, help="Experiment output directory")
  parser.add_argument("--export-logits", action="store_true")
  args = parser.parse_args()

  config = load_config(args.config)
  configure_caches(config)
  manifest_path = Path(args.manifest)
  records = load_manifest(
    manifest_path, allowed_splits={config["dataset"].get("split", "test")}
  )
  manifest_hash = file_sha256(manifest_path)
  output = prepare_experiment(
    args.output,
    config,
    args.config,
    {
      "manifest_sha256": manifest_hash,
      "model_id": MODEL_ID,
      "model_revision": MODEL_REVISION,
    },
  )
  predictions_path, failures_path = (
    output / "predictions.jsonl",
    output / "failures.jsonl",
  )
  done = completed_ids(predictions_path)
  recognizer = recognizer_from_config(config)  # exactly once per process
  metadata_path = output / "metadata.json"
  metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
  metadata["model"] = recognizer.metadata.to_dict()
  metadata_path.write_text(
    json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
  )
  logits_dir = output / "logits"
  if args.export_logits:
    logits_dir.mkdir(exist_ok=True)
  batch_size = int(config["inference"].get("batch_size", 1))
  if batch_size < 1:
    raise ValueError("inference.batch_size must be at least 1")

  with (
    predictions_path.open("a", encoding="utf-8") as predictions,
    failures_path.open("a", encoding="utf-8") as failures,
  ):
    pending = [item for item in records if item.utt_id not in done]
    for offset in range(0, len(pending), batch_size):
      # The chunk size is operationally configurable. Each item still uses the
      # exact single-utterance path until padded-batch equivalence is available.
      for item in pending[offset : offset + batch_size]:
        started = time.perf_counter()
        manifest_audio_path = Path(item.audio_path).expanduser()
        if not manifest_audio_path.is_absolute():
          manifest_audio_path = manifest_path.parent / manifest_audio_path
        try:
          if item.audio_sha256 is not None and (
            file_sha256(manifest_audio_path) != item.audio_sha256
          ):
            raise ValueError("Audio bytes differ from the manifest fingerprint")
          audio = load_audio(manifest_audio_path, 16_000)
          result = recognizer.transcribe(audio.samples, audio.sample_rate)
          latency = time.perf_counter() - started
          record = PredictionRecord(
            utt_id=item.utt_id,
            dataset=item.dataset,
            language=item.language,
            audio_path=audio.path,
            audio_duration_sec=audio.duration_sec,
            reference_ipa=item.reference_ipa,
            raw_predicted_phones=result.raw_phones,
            processed_ipa=result.processed_ipa,
            inference_latency_sec=latency,
            model_id=MODEL_ID,
            model_revision=MODEL_REVISION,
            error=None,
            audio_sha256=item.audio_sha256,
          )
          if args.export_logits:
            import numpy as np

            np.save(
              logits_dir / f"{item.utt_id}.npy",
              recognizer.frame_logits(audio.samples, audio.sample_rate),
              allow_pickle=False,
            )
          _append(predictions, record)
        except Exception as exc:  # keep the dataset run incremental and auditable
          record = PredictionRecord(
            utt_id=item.utt_id,
            dataset=item.dataset,
            language=item.language,
            audio_path=str(manifest_audio_path),
            audio_duration_sec=item.duration_sec,
            reference_ipa=item.reference_ipa,
            raw_predicted_phones=None,
            processed_ipa=None,
            inference_latency_sec=time.perf_counter() - started,
            model_id=MODEL_ID,
            model_revision=MODEL_REVISION,
            error=f"{type(exc).__name__}: {exc}",
          )
          _append(failures, record)


if __name__ == "__main__":
  main()
