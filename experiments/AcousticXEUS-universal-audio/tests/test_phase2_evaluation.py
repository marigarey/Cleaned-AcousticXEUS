import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.datasets.manifest import ManifestRecord, audio_sha256, write_manifest
from src.evaluation.alignment import align_phones
from src.evaluation.comparison import compare_artifacts, load_artifact, validate_pair
from src.evaluation.import_predictions import import_predictions


def test_alignment_positions_and_tie_order() -> None:
  steps = align_phones(["a", "b", "c"], ["a", "x", "c", "d"])
  assert [step.operation for step in steps] == [
    "match",
    "substitution",
    "match",
    "insertion",
  ]
  assert steps[1].reference_index == 1
  assert steps[1].predicted_index == 1


def _artifact(model: str, prediction: str, recording: str = "r"):
  return {
    "utt_id": "u",
    "model": model,
    "prediction_ipa": prediction,
    "audio_sha256": "a" * 64,
    "clip_start_sec": 0.0,
    "clip_end_sec": 1.0,
    "audio_duration_sec": 1.0,
    "reference_ipa": "a",
    "dataset": "toy",
    "split": "test",
    "language": "eng",
    "recording_id": recording,
    "speaker_id": "s",
    "normalization_protocol": "phone_aware",
    "metric_protocol": "phone_aware",
  }


def test_prediction_identity_matching_and_comparison(tmp_path: Path) -> None:
  left, right = _artifact("left", "a"), _artifact("right", "b")
  validate_pair(left, right)
  incompatible = {**right, "audio_sha256": "b" * 64}
  with pytest.raises(ValueError, match="audio_sha256"):
    validate_pair(left, incompatible)
  report = compare_artifacts(
    {"left": {"u": left}, "right": {"u": right}}, bootstrap_repetitions=20
  )
  assert report["intersection"]["left"]["micro"]["per"] == 0
  assert report["intersection"]["right"]["micro"]["per"] == 100

  path = tmp_path / "artifact.jsonl"
  bad = dict(left)
  bad.pop("audio_sha256")
  path.write_text(json.dumps(bad) + "\n")
  with pytest.raises(ValueError, match="identity"):
    load_artifact(path)


def test_phase1_metric_artifact_regression() -> None:
  metrics = json.loads(Path("experiments/baseline/doreco/metrics.json").read_text())
  overall = metrics["phone_aware"]["overall"]
  assert overall["utterances"] == 3359
  assert overall["micro"]["per"] == pytest.approx(49.74631804321027)
  assert overall["micro"]["pfer"] == pytest.approx(19.905388628963482)
  assert overall["substitutions"] == 23853
  assert overall["deletions"] == 12752
  assert overall["insertions"] == 1732


def test_external_prediction_import_uses_manifest_identity(tmp_path: Path) -> None:
  audio = tmp_path / "u.wav"
  sf.write(audio, np.zeros(160, dtype=np.float32), 16_000)
  manifest = tmp_path / "manifest.jsonl"
  write_manifest(
    [
      ManifestRecord(
        "u",
        str(audio),
        "toy",
        "eng",
        "s",
        "test",
        "a",
        0.01,
        recording_id="r",
      )
    ],
    manifest,
  )
  predictions = tmp_path / "predictions.jsonl"
  predictions.write_text(
    json.dumps({"utt_id": "u", "phones": "a", "audio_sha256": audio_sha256(audio)})
    + "\n"
  )
  rows, report = import_predictions(
    manifest,
    predictions,
    model="external",
    prediction_field="phones",
  )
  assert report["full_coverage"] is True
  assert rows[0]["audio_sha256"]
  assert rows[0]["recording_id"] == "r"
