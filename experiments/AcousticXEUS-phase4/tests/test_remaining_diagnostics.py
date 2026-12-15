import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from src.datasets.manifest import ManifestRecord, audio_sha256, write_manifest
from src.diagnostics.preflight import run_preflight
from src.diagnostics.synthesis import synthesize
from src.evaluation.external_inference import run_external
from src.evaluation.import_predictions import import_predictions
from src.robustness.benchmark import stratified_sample
from src.workflow import WorkflowError, run_workflow


def _manifest(tmp_path: Path) -> tuple[Path, Path]:
  audio = tmp_path / "u.wav"
  sf.write(audio, np.zeros(320, dtype=np.float32), 16_000)
  manifest = tmp_path / "manifest.jsonl"
  write_manifest(
    [
      ManifestRecord(
        "u",
        str(audio),
        "toy",
        "eng",
        "speaker",
        "test",
        "a b",
        0.02,
        original_phone_tokens=["a", "b"],
        recording_id="recording",
        audio_sha256=audio_sha256(audio),
      )
    ],
    manifest,
  )
  return manifest, audio


def test_stratified_sample_is_reproducible_and_language_balanced() -> None:
  records = [
    SimpleNamespace(
      utt_id=f"{language}-{index}",
      language=language,
      recording_id=f"{language}-r{index}",
      reference_ipa="a",
    )
    for language in ("a", "b", "c")
    for index in range(4)
  ]
  first = stratified_sample(records, 6, 19)
  second = stratified_sample(list(reversed(records)), 6, 19)
  assert [item.utt_id for item in first] == [item.utt_id for item in second]
  assert {item.language for item in first} == {"a", "b", "c"}


def test_import_rejects_missing_consumed_audio_hash(tmp_path: Path) -> None:
  manifest, _ = _manifest(tmp_path)
  predictions = tmp_path / "predictions.jsonl"
  predictions.write_text('{"utt_id":"u","phones":"a b"}\n')
  with pytest.raises(ValueError, match="actual audio consumed"):
    import_predictions(manifest, predictions, model="mock", prediction_field="phones")


def test_external_adapter_exports_explicit_tokens_and_failures_are_not_faked(
  tmp_path: Path,
) -> None:
  manifest, _ = _manifest(tmp_path)
  config = tmp_path / "external.toml"
  config.write_text(
    f'''[adapters.mock]
python = "{sys.executable}"
output_format = "space_tokens"
command = ["{{python}}", "-c", "print('a b')"]
'''
  )
  rows, report = run_external(manifest, config, "mock")
  assert report["status"] == "completed"
  assert rows[0]["prediction_phones"] == ["a", "b"]
  assert rows[0]["audio_sha256"]

  failed = tmp_path / "failed.toml"
  failed.write_text(
    f'''[adapters.failed]
python = "{sys.executable}"
command = ["{{python}}", "-c", "raise SystemExit(4)"]
'''
  )
  failed_rows, failed_report = run_external(manifest, failed, "failed")
  assert failed_report["failures"] == 1
  assert failed_rows[0]["inference_error"].startswith("exit 4")
  assert failed_rows[0]["prediction_phones"] == []

  blocked = tmp_path / "blocked.toml"
  blocked.write_text(
    """[adapters.missing]
python = "/no/such/python"
checkpoint = "/no/such/checkpoint"
command = ["{python}"]
"""
  )
  rows, report = run_external(manifest, blocked, "missing")
  assert rows == []
  assert report["status"] == "blocked"
  assert report["synthetic_results_generated"] is False


def test_preflight_validates_fixture_identity_and_permissions(tmp_path: Path) -> None:
  manifest, _ = _manifest(tmp_path)
  config = tmp_path / "preflight.toml"
  config.write_text(
    f'''[packages]
numpy = ">=1"

[datasets.fixture]
path = "{manifest}"
utterances = 1
validate_audio = true

[writable.output]
path = "{tmp_path / "output"}"

[resources]
storage_path = "{tmp_path}"
minimum_free_bytes = 1
require_cuda = false
'''
  )
  report = run_preflight(config)
  assert report["status"] == "passed"
  assert report["counts"]["blocked"] == 0


def test_workflow_enforces_storage_and_revalidates_resume(tmp_path: Path) -> None:
  output = tmp_path / "out"
  config = tmp_path / "workflow.toml"
  script = (
    "import json; from pathlib import Path; "
    "Path(r'{output_root}/done.json').write_text(json.dumps(dict(complete=True)))"
  )
  config.write_text(
    f'''[variables]
output_root = "{output}"

[stages.one]
command = ["-c", "{script}"]
outputs = ["{{output_root}}/done.json"]
estimated_storage_bytes = 10
'''
  )
  with pytest.raises(WorkflowError, match="exceeds budget"):
    run_workflow(config, storage_budget_bytes=1)
  run_workflow(config, storage_budget_bytes=1_000_000)
  (output / "done.json").write_text("not json")
  report = run_workflow(config, resume=True, storage_budget_bytes=1_000_000)
  assert report["stages"][0]["status"] == "completed"
  assert json.loads((output / "done.json").read_text()) == {"complete": True}


def test_synthesis_marks_missing_optional_evidence_pending(tmp_path: Path) -> None:
  completed = tmp_path / "completed.json"
  completed.write_text('{"status":"completed","micro":{"per":10}}')
  config = tmp_path / "synthesis.toml"
  config.write_text(
    f'''[evidence.robustness]
path = "{completed}"
membership = "fixture"
model_identity = "mock"
evaluation_protocol = "paired"

[evidence.representation_probes]
path = "{tmp_path / "missing.json"}"
membership = "fixture"
model_identity = "mock"
evaluation_protocol = "probe"
'''
  )
  report = synthesize(config)
  assert report["completion_status"] == "completed"
  assert (
    report["experiments"]["representation_probes"]["completion_status"] == "pending"
  )
  blank_priority = next(
    item
    for item in report["phase3_priorities"]
    if item["modification"] == "Adaptive CTC blank calibration"
  )
  assert blank_priority["implementation_priority"] == "high"


def test_interrupted_workflow_records_failure_and_can_retry(tmp_path: Path) -> None:
  output = tmp_path / "run"
  config = tmp_path / "workflow.toml"
  config.write_text(
    f'''[variables]
output_root = "{output}"

[stages.work]
command = ["-c", "raise SystemExit(7)"]
outputs = ["{{output_root}}/result.json"]
'''
  )
  with pytest.raises(WorkflowError, match="exit code 7"):
    run_workflow(config)
  failure = json.loads((output / "failure.json").read_text())
  assert failure["stage"] == "work"
  assert '"status": "failed"' in (output / "progress.jsonl").read_text()

  script = (
    "import json; from pathlib import Path; "
    "Path(r'{output_root}/result.json').write_text(json.dumps(dict(ok=True)))"
  )
  config.write_text(
    f'''[variables]
output_root = "{output}"

[stages.work]
command = ["-c", "{script}"]
outputs = ["{{output_root}}/result.json"]
'''
  )
  report = run_workflow(config, resume=True)
  assert report["stages"][0]["status"] == "completed"
