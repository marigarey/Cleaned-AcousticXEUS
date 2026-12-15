import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from test_phase4_efficiency import _fake_recognizer

from src.artifacts import atomic_write_json
from src.config import file_sha256
from src.efficiency.truncation import full_backbone_to_layer
from src.inference import benchmark_b2, deployment
from src.inference.deployment import InputRecord, Runner, SharedObservationCache
from src.inference.execution import VALIDATION_SCHEMA, validation_identity
from src.inference.validate_b2 import (
  compare_windows,
  development_cases,
  validate,
  window,
)
from src.phase3.calibration import Calibration, calibrate_logits
from src.phase3.types import CTCOutput
from src.phase3b.model import Phase3BModel

DECODER = {
  "decoder": "beam",
  "beam_width": 3,
  "blank_bias": -0.2,
  "temperature": 0.8,
  "token_prune": 2,
}


@pytest.fixture()
def fixture(tmp_path):
  recognizer, _ = _fake_recognizer()
  encoder = recognizer._model.model.encoder
  encoder.encoders.extend(type(encoder.encoders[0])(i) for i in range(17, 20))
  recognizer._model.model.frontend.layers[0].kernel_size = 3
  recognizer.ctc_diagnostic_spec = lambda: {
    "blank_id": 0,
    "receptive_field_samples": 3,
  }

  def full(samples, **options):
    result = full_backbone_to_layer(recognizer, samples, layer=12)
    return CTCOutput(
      logits={"final": result.logits},
      representations={"12": result.representation},
      valid_mask=np.ones(len(result.frame_timestamps_sec), dtype=bool),
      frame_timestamps_sec=result.frame_timestamps_sec,
      vocabulary=recognizer.vocabulary,
      blank_id=0,
      blank_token="<blank>",
      sample_rate=16000,
      duration_sec=len(samples) / 16000,
      stride_samples=1,
      receptive_field_samples=3,
      metadata={},
    ).validate()

  recognizer.phase3_ctc_output = full
  bundle = tmp_path / "old-bundle.pt"
  write_bundle(bundle)
  runner = Runner(str(bundle), "cpu", None, recognizer=recognizer)
  proof = tmp_path / "equivalence.json"
  atomic_write_json(
    proof,
    {
      "schema": VALIDATION_SCHEMA,
      "identity": validation_identity(runner),
      "validated": True,
      "historical_cases": 3,
      "chunked_cases": 2,
    },
  )
  return recognizer, bundle, proof


def write_bundle(path, inputs=None, *, head_strategy="replacement", a7=None):
  inputs = inputs or {"12": 1}
  model = Phase3BModel(inputs, 4, 2, dropout=0, head_strategy=head_strategy)
  with torch.no_grad():
    model.ipa_head.bias.copy_(torch.tensor([-2.0, 2.0]))
  torch.save(
    {
      "context": {
        "schema": deployment.BUNDLE_SCHEMA,
        "kind": "phase3b",
        "experiment": "arbitrary-display-name",
        "checkpoint_sha256": "fake-checkpoint",
        "decoder": DECODER,
        "a7": a7,
      },
      "model": model.state_dict(),
      "metadata": {**model.checkpoint_metadata(), "neural_constructor": {"dropout": 0}},
      "vocabulary": ["<blank>", "a"],
      "blank_id": 0,
    },
    path,
  )


def test_fixed_matches_trained_head_and_preserves_self_conditioning(fixture):
  recognizer, bundle, proof = fixture
  full = Runner(str(bundle), "cpu", None, recognizer=recognizer)
  fixed = Runner(
    str(bundle),
    "cpu",
    None,
    recognizer=recognizer,
    execution_mode="fixed",
    validation=proof,
  )
  core = recognizer._model.model
  waveform = np.linspace(-0.2, 0.2, 24, dtype=np.float32)
  expected = window(full, waveform, "frozen")
  calls_before = recognizer.verify_calls
  calls = []
  hooks = [
    core.ctc.ctc_lo.register_forward_hook(lambda *_: calls.append("ctc")),
    core.encoder.after_norm.register_forward_hook(lambda *_: calls.append("norm")),
  ]
  try:
    actual = window(fixed, waveform, "frozen")
  finally:
    for hook in hooks:
      hook.remove()
  assert calls == ["ctc", "ctc"]
  assert compare_windows(expected, actual, {"atol": 0, "rtol": 0})["validated"]
  assert fixed.execution["executed_encoder_layers"] == list(range(1, 13))
  assert full.execution["executed_encoder_layers"] == list(range(1, 20))
  assert fixed.execution["resident_parameters"] == full.execution["resident_parameters"]
  np.testing.assert_array_equal(
    actual["calibrated_logits"],
    calibrate_logits(actual["head_logits"], 0, Calibration(0.8, -0.2)),
  )
  assert not np.array_equal(
    actual["head_logits"], expected["observation"].logits["final"]
  )
  assert recognizer.verify_calls == calls_before


@pytest.mark.parametrize(
  "forced_ids, expected", [([1, 0, 1], ["a", "a"]), ([0, 0, 0], [])]
)
def test_repeated_and_empty_decoding(fixture, forced_ids, expected):
  recognizer, bundle, proof = fixture
  for mode in ("full", "fixed"):
    runner = Runner(
      str(bundle),
      "cpu",
      None,
      recognizer=recognizer,
      execution_mode=mode,
      validation=proof,
    )

    def logits(_module, _inputs, result):
      values = torch.full_like(result, -20)
      values[0, torch.arange(3), forced_ids] = 20
      return values

    hook = runner.model.ipa_head.register_forward_hook(logits)
    try:
      for decoder in ("greedy", "frozen"):
        assert (
          window(runner, np.zeros(5, dtype=np.float32), decoder)["phones"] == expected
        )
        assert window(runner, np.zeros(2, dtype=np.float32), decoder)["phones"] == []
    finally:
      hook.remove()


@pytest.mark.parametrize("architecture", [{"final": 1}, {"12": 1, "final": 1}])
def test_policy_rejects_incompatible_architecture_and_auto_falls_back(
  fixture, tmp_path, architecture
):
  recognizer, _, proof = fixture
  bundle = tmp_path / "misnamed-B2.pt"
  write_bundle(bundle, architecture)
  with pytest.raises(ValueError, match="other than layer 12"):
    Runner(str(bundle), "cpu", None, recognizer=recognizer, execution_mode="fixed")
  runner = Runner(
    str(bundle),
    "cpu",
    None,
    recognizer=recognizer,
    execution_mode="auto",
    validation=proof,
  )
  assert runner.execution["effective_mode"] == "full"
  assert runner.execution["fallback_reason"]


def test_auto_requires_receipt_and_validates_exact_bundle(fixture):
  recognizer, bundle, proof = fixture
  options = {"recognizer": recognizer, "execution_mode": "auto"}
  assert (
    Runner(str(bundle), "cpu", None, **options).execution["effective_mode"] == "full"
  )
  assert (
    Runner(str(bundle), "cpu", None, validation=proof, **options).execution[
      "effective_mode"
    ]
    == "fixed"
  )
  payload = json.loads(proof.read_bytes())
  payload["identity"]["bundle_sha256"] = "different"
  atomic_write_json(proof, payload)
  assert (
    Runner(str(bundle), "cpu", None, validation=proof, **options).execution[
      "effective_mode"
    ]
    == "full"
  )


def test_chunking_and_cache_path_isolation(fixture, tmp_path):
  recognizer, bundle, proof = fixture
  observe = SharedObservationCache(recognizer)
  options = {"recognizer": recognizer, "observe": observe}
  full = Runner(str(bundle), "cpu", None, **options)
  fixed = Runner(
    str(bundle), "cpu", None, execution_mode="fixed", validation=proof, **options
  )
  samples = np.linspace(-0.2, 0.2, 24, dtype=np.float32)
  assert observe(samples).logits
  fixed_observation = observe.fixed(samples, representations=("12",), heads=())
  assert not fixed_observation.logits
  assert (
    observe.fixed(samples.copy(), representations=("12",), heads=())
    is fixed_observation
  )
  with pytest.raises(ValueError, match="only supports"):
    observe.fixed(samples, representations=("final",), heads=("final",))
  path = tmp_path / "sample.wav"
  sf.write(path, samples, 16000, subtype="FLOAT")
  record = InputRecord("r", path, {})
  options = dict(
    maximum_chunk_sec=12 / 16000,
    context_sec=2 / 16000,
    overlap_sec=2 / 16000,
    normalize=False,
    diagnostics=False,
  )
  a, b = [
    deployment.transcribe_record(runner, record, **options) for runner in (full, fixed)
  ]
  assert len(a["chunks"]) > 1
  assert a["chunks"] == b["chunks"]
  assert a["phone_intervals"] == b["phone_intervals"]
  assert deployment._textgrid(a) == deployment._textgrid(b)


def test_batch_resume_reuses_full_and_rejects_changed_execution(
  fixture, tmp_path, monkeypatch
):
  recognizer, bundle, proof = fixture
  monkeypatch.setattr(deployment.PhoneticXEUSRecognizer, "load", lambda **_: recognizer)
  audio = tmp_path / "sample.wav"
  sf.write(audio, np.zeros(8, dtype=np.float32), 16000)
  command = [
    "deployment",
    "batch",
    "--model",
    str(bundle),
    "--input",
    str(audio),
    "--output",
    str(tmp_path / "batch"),
  ]
  monkeypatch.setattr(sys, "argv", command)
  deployment.main()
  original = deployment._one
  monkeypatch.setattr(
    deployment, "_one", lambda *_: pytest.fail("resume reran inference")
  )
  deployment.main()
  monkeypatch.setattr(deployment, "_one", original)
  monkeypatch.setattr(
    sys, "argv", [*command, "--execution-mode", "fixed", "--validation", str(proof)]
  )
  with pytest.raises(ValueError, match="receipt"):
    deployment.main()


def test_benchmark_matches_audio_and_isolates_measurements():
  row = {
    "recording_id": "r",
    "repetition": 0,
    "audio_sha256": "audio",
    "tokens_sha256": "tokens",
    "seconds": 2.0,
    "audio_seconds": 8.0,
    "components_seconds": {"head_path_seconds": 0.2},
  }
  full = {"pid": 1, "rows": [row]}
  fixed = {"pid": 2, "rows": [{**row, "seconds": 1.0}]}
  metrics = benchmark_b2.compare_workers(full, fixed)
  assert metrics["mean_speedup"] == 2
  assert metrics["mean_latency_reduction_percent"] == 50
  assert metrics["fixed"]["real_time_factor"] == 1 / 8
  with pytest.raises(ValueError, match="isolated"):
    benchmark_b2.compare_workers(full, full)
  with pytest.raises(ValueError, match="identical"):
    benchmark_b2.compare_workers(
      full, {**fixed, "rows": [{**row, "tokens_sha256": "bad"}]}
    )


def test_benchmark_launches_independent_workers_and_writes_reports(
  fixture, tmp_path, monkeypatch
):
  _, bundle, proof = fixture
  audio = tmp_path / "sample.wav"
  sf.write(audio, np.zeros(32, dtype=np.float32), 16000)
  calls = []

  def run_worker(command, *, check):
    assert check and command[1:4] == ["-m", "src.inference.benchmark_b2", "--worker"]
    job = json.loads(Path(command[-1]).read_text())
    calls.append(job)
    atomic_write_json(
      job["result"],
      {
        "pid": len(calls),
        "execution": {"effective_mode": job["mode"]},
        "cold_memory": {"peak_rss_bytes": 42},
        "warm_memory": {"peak_rss_bytes": 43},
        "rows": [
          {
            "recording_id": "sample",
            "repetition": 0,
            "audio_sha256": "audio",
            "tokens_sha256": "tokens",
            "seconds": 1 if job["mode"] == "fixed" else 2,
            "audio_seconds": 2,
            "components_seconds": {"head_path_seconds": 0.25},
          }
        ],
      },
    )

  monkeypatch.setattr(benchmark_b2.subprocess, "run", run_worker)
  output = tmp_path / "profiles"
  benchmark_b2.benchmark(
    Namespace(
      input=str(audio),
      prepare=None,
      bundle=str(bundle),
      validation=str(proof),
      output=str(output),
      device="cpu",
      seed=4901,
      limit=1,
    )
  )
  assert [job["mode"] for job in calls] == ["fixed", "full"]
  assert calls[0]["options"] == calls[1]["options"]
  profile = json.loads((output / "profile-cpu.json").read_text())
  assert profile["comparison"]["mean_speedup"] == 2
  assert (output / "execution_summary.json").is_file()
  assert (output / "optimized_inference_report.md").is_file()


def test_resident_request_preserves_fixed_execution_without_cuda(fixture):
  recognizer, bundle, proof = fixture
  runner = Runner(
    str(bundle),
    "cpu",
    None,
    recognizer=recognizer,
    execution_mode="fixed",
    validation=proof,
    resident_model_reduction=True,
  )
  assert runner.execution["effective_mode"] == "fixed"
  residency = runner.execution["resident_model_reduction"]
  assert residency["requested"] and not residency["effective"]
  assert residency["fallback_reason"]


def test_development_sampling_keeps_strata_and_skips_protected():
  rows = [
    {
      "cohort": cohort,
      "duration_sec": duration,
      "partition": "development",
      "recording_cluster": str(index),
      "utt_id": str(index),
    }
    for index, (cohort, duration) in enumerate(
      [("known_span", 0.4), ("full_utterance", 3.0), ("full_utterance", 10.0)]
    )
  ]
  assert development_cases([*rows, {**rows[0], "partition": "protected"}], 3, 9) == (
    development_cases(list(reversed(rows)), 3, 9)
  )


def test_historical_validation_workflow_with_native_crop(
  fixture, tmp_path, monkeypatch
):
  recognizer, bundle, _ = fixture
  monkeypatch.setattr(deployment.PhoneticXEUSRecognizer, "load", lambda **_: recognizer)
  run = tmp_path / "finished"
  run.mkdir()
  readable = torch.load(bundle, weights_only=True)
  digest = file_sha256(bundle)
  readable["context"]["source"] = {"checkpoint_sha256": digest}
  packed = tmp_path / "historical-bundle.pt"
  torch.save(readable, packed)
  name = readable["context"]["experiment"]
  audio = tmp_path / "audio.wav"
  samples = np.linspace(-1, 1, 40, dtype=np.float32)
  sf.write(audio, samples, 16000, subtype="FLOAT")
  cases = [
    {"utt_id": "full", "cohort": "full_utterance", "duration_sec": 40 / 16000},
    {
      "utt_id": "span",
      "cohort": "known_span",
      "duration_sec": 20 / 16000,
      "native_crop": [5, 25],
    },
  ]
  for case in cases:
    case.update(
      partition="development",
      recording_cluster="r",
      source_sample_rate=16000,
      audio_path=str(audio),
      audio_sha256=file_sha256(audio),
      reference=["a"],
    )
  model = Runner(str(packed), "cpu", None, recognizer=recognizer)
  evaluation = {"partition": "development"}
  for mode, key in (
    ("greedy", "primary_greedy_results"),
    ("frozen", "decoder_calibrated_results"),
  ):
    evaluation[key] = {
      name: {
        "rows": [
          {
            "utt_id": case["utt_id"],
            "cohort": case["cohort"],
            "recording_cluster": "r",
            "reference_tokens": ["a"],
            "hypothesis_tokens": window(
              model, samples[slice(*case.get("native_crop", (0, 40)))], mode
            )["phones"],
          }
          for case in cases
        ]
      }
    }
  state = {}
  for stage, value in (
    ("prepare", {"records": cases}),
    (
      "select",
      {"experiments": {name: {"status": "trained", "checkpoint": str(bundle)}}},
    ),
    ("calibrate", {"experiments": {name: {"selected": DECODER}}}),
    ("evaluate", evaluation),
    ("estimate", {"checkpoint_sha256": "fake-checkpoint"}),
  ):
    path = run / f"{stage}.json"
    atomic_write_json(path, value)
    state[stage] = {"sha256": file_sha256(path)}
  atomic_write_json(run / "workflow_state.json", state)
  args = Namespace(
    run=str(run),
    bundle=str(packed),
    device="cpu",
    cache_dir=None,
    limit=4,
    seed=49,
    output=str(tmp_path / "validation"),
    stage="historical",
    atol=0,
    rtol=0,
    chunk_input=None,
    chunk_seconds=8.0,
    resident_model_reduction=False,
    fixed_validation=None,
  )
  assert validate(args)
  args.stage = "fixed"
  assert validate(args)
  receipt = Path(args.output) / "equivalence.json"
  assert json.loads(receipt.read_text())["historical_prediction_agreement"] == 4
  assert (
    Runner(
      str(packed),
      "cpu",
      None,
      recognizer=recognizer,
      execution_mode="fixed",
      validation=receipt,
    ).execution["effective_mode"]
    == "fixed"
  )


@pytest.mark.integration
@pytest.mark.skipif(
  os.environ.get("ACOUSTICXEUS_B2_RUN") is None,
  reason="requires Bascom Phase 3B artifacts and opt-in",
)
def test_opt_in_real_b2_equivalence(tmp_path):
  args = Namespace(
    run=os.environ["ACOUSTICXEUS_B2_RUN"],
    bundle=os.environ["ACOUSTICXEUS_B2_BUNDLE"],
    device=os.environ.get("ACOUSTICXEUS_B2_DEVICE", "cpu"),
    cache_dir=os.environ.get("ACOUSTICXEUS_B2_HF_CACHE"),
    limit=6,
    seed=4901,
    output=str(tmp_path),
    stage="historical",
    atol=1e-5,
    rtol=1e-5,
    chunk_input=None,
    chunk_seconds=8.0,
    resident_model_reduction=False,
    fixed_validation=None,
  )
  assert validate(args)
  args.stage = "fixed"
  assert validate(args)
