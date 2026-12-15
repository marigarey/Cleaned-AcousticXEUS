import json
from pathlib import Path

import pytest

from src.experiment import ExperimentError, prepare_experiment
from src.inference.batch import completed_ids


def _config() -> dict:
  return {
    "model": {},
    "device": {},
    "precision": {},
    "dataset": {},
    "inference": {},
    "evaluation": {},
    "benchmark": {},
  }


def test_resume_only_successful_unique_ids(tmp_path: Path) -> None:
  path = tmp_path / "predictions.jsonl"
  path.write_text(
    json.dumps({"utt_id": "ok", "error": None})
    + "\n"
    + json.dumps({"utt_id": "failed", "error": "x"})
    + "\n"
  )
  assert completed_ids(path) == {"ok"}


def test_resume_rejects_duplicate_predictions(tmp_path: Path) -> None:
  path = tmp_path / "predictions.jsonl"
  path.write_text('{"utt_id":"u","error":null}\n{"utt_id":"u","error":null}\n')
  with pytest.raises(RuntimeError, match="duplicate"):
    completed_ids(path)


def test_experiment_rejects_incompatible_config(tmp_path: Path) -> None:
  config_file = tmp_path / "config.toml"
  config_file.write_text("x = 1\n")
  prepare_experiment(tmp_path / "run", _config(), config_file, {"manifest_sha256": "a"})
  changed = _config()
  changed["inference"] = {"batch_size": 2}
  with pytest.raises(ExperimentError, match="incompatible"):
    prepare_experiment(tmp_path / "run", changed, config_file, {"manifest_sha256": "a"})
