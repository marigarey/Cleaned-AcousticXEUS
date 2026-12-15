import json
import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.signal import lfilter

from src.artifacts import atomic_write_json
from src.config import file_sha256
from src.models.phoneticxeus import PhoneticXEUSRecognizer
from src.phase3c import reporting
from src.phase3c.acoustic import (
  FAILED,
  INAPPLICABLE,
  Config,
  Track,
  extract,
  feature_groups,
)
from src.phase3c.alignment import align
from src.phase3c.cache import AcousticCache
from src.phase3c.evaluation import paired, score_tokens, summarize
from src.phase3c.experiments import MATRIX, select
from src.phase3c.inference import load_bundle, pack, phone_times, recognize
from src.phase3c.model import ConditionedModel
from src.phase3c.normalization import fit, transform
from src.phase3c.workflow import Workflow


def _tone(freq, seconds=0.3, rate=16000):
  return 0.6 * np.sin(2 * np.pi * freq * np.arange(round(seconds * rate)) / rate)


def _col(track, name):
  return track.values[:, track.names.index(name)]


def test_audio_measurements_distinguish_silence_failure_and_valid_unusual_pitch():
  silence = extract(np.zeros(4000), 16000)
  assert not np.isfinite(_col(silence, "f0")).any()
  assert (silence.status[:, silence.names.index("f0")] == INAPPLICABLE).all()
  assert np.all(_col(silence, "rms") == 0)
  very_short = extract(np.ones(5), 16000)
  assert very_short.values.shape == (0, len(silence.names))
  short = extract(_tone(205, seconds=0.03), 16000)
  assert (short.status[:, short.names.index("f0")] == FAILED).all()
  high = extract(_tone(901), 16000, Config(pitch_ceiling_hz=1300))
  assert np.nanmedian(_col(high, "f0")) == pytest.approx(901, abs=12)
  low = extract(_tone(39, seconds=0.6), 16000, Config(pitch_floor_hz=25))
  assert np.nanmedian(_col(low, "f0")) == pytest.approx(39, abs=3)
  clipped = extract(np.clip(6 * _tone(205), -1, 1), 16000)
  clean = extract(_tone(205), 16000)
  idx = clean.names.index("rms")
  assert clipped.reliability[:, idx].mean() < clean.reliability[:, idx].mean()
  noise = extract(np.random.default_rng(8).normal(0, 0.08, 4800), 16000)
  assert np.nanmedian(_col(noise, "flatness")) > np.nanmedian(_col(clean, "flatness"))


def test_harmonic_source_filter_and_chunked_geometry():
  rate = 16000
  waveform = np.zeros(rate // 2)
  waveform[::145] = 1
  for center in (550, 1550, 2650, 3650):
    radius = np.exp(-np.pi * 90 / rate)
    waveform = lfilter(
      [1], [1, -2 * radius * np.cos(2 * np.pi * center / rate), radius**2], waveform
    )
  waveform *= 0.8 / np.max(np.abs(waveform))
  config = Config(mel_bins=8)
  track = extract(waveform, rate, config, offset=12.0)
  chunked = extract(waveform, rate, replace(config, chunk_seconds=0.09), offset=12.0)
  np.testing.assert_array_equal(track.times, chunked.times)
  np.testing.assert_allclose(_col(track, "rms"), _col(chunked, "rms"), rtol=1e-6)
  formants = np.column_stack([_col(track, f"f{i}_hz") for i in range(1, 5)])
  assert np.isfinite(formants).sum() > len(formants)
  assert np.nanmedian(formants[:, 0]) == pytest.approx(550, abs=350)
  assert np.nanmedian(_col(track, "f0")) == pytest.approx(rate / 145, abs=10)
  assert "logmel_7" in track.names


def test_alignment_never_crosses_missing_pitch_and_respects_crop_padding():
  track = Track(
    np.array([[1], [np.nan], [3], [5]], dtype=np.float32),
    np.array([[2], [1], [2], [2]], dtype=np.uint8),
    np.array([[1], [0], [1], [1]], dtype=np.float32),
    np.array([4, 4.01, 4.02, 4.03]),
    np.ones(4, bool),
    {"pitch": ["f0"]},
    {"hop_sec": 0.01},
  )
  centers = [3.99, 4.005, 4.01, 4.02, 4.025, 4.03, 4.05]
  mask = [1, 1, 1, 1, 1, 0, 1]
  aligned = align(track, centers, mask, method="linear")
  assert aligned.valid.ravel().tolist() == [
    False,
    False,
    False,
    True,
    True,
    False,
    False,
  ]
  assert aligned.values[4, 0] == pytest.approx(4)
  for method in ("weighted", "pool"):
    result = align(
      track, [4, 4.01, 4.026], [True] * 3, method=method, receptive_field_sec=0.08
    )
    assert result.values[0, 0] == 1
    assert not result.valid[1].any()
    assert 3 < result.values[2, 0] <= 5
  long_hop = extract(_tone(200, rate=22050), 22050, Config(hop_sec=0.013))
  shifted = align(
    long_hop, np.arange(1, 12) * 0.020, np.ones(11, bool), method="nearest"
  )
  assert shifted.values.shape == (11, len(long_hop.names))


def test_training_only_normalization_round_trip_and_fallback(tmp_path):
  track = extract(_tone(210), 16000)
  with pytest.raises(ValueError, match="only fit"):
    fit([("protected", "s", track)], names=track.names)
  stats = fit([("training", "s", track)], names=track.names, capacity=11)
  destination = tmp_path / "normalization.json"
  atomic_write_json(destination, stats)
  restored = json.loads(destination.read_text())
  for mode in ("standard", "robust", "speaker", "log"):
    assert np.isfinite(transform(track, mode, restored)).all()
  np.testing.assert_array_equal(
    transform(track, "speaker", restored), transform(track, "utterance", restored)
  )
  assert restored["standard"]["count"][track.names.index("f0")] > 0


def _model(layers, mode="C7"):
  model = ConditionedModel(dict.fromkeys(layers, 8), 12, 4, dropout=0.0)
  spec = select([mode], {}, continuation=True)[mode]
  schema = feature_groups(Config())
  model.add_acoustics(schema, spec, {"width": 6, "dropout": 0.0})
  return model, sum(map(len, schema.values()))


@pytest.mark.parametrize("layers", [("final",), ("12",), ("12", "final")])
@pytest.mark.parametrize("experiment", ["C5", "C7", "C8", "C9"])
def test_conditioning_identity_missingness_padding_and_gradients(layers, experiment):
  model, width = _model(layers, experiment)
  neural = {name: torch.randn((2, 6, 8), requires_grad=True) for name in layers}
  mask = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])
  features = torch.randn((2, 6, width))
  availability = torch.ones_like(features, dtype=torch.bool)
  availability[:, 1] = False
  rel = torch.full_like(features, 0.25)
  reference = model.predict(model.encode_neural(neural, mask), mask)
  result = model(neural, mask, acoustic=(features, availability, rel))
  torch.testing.assert_close(
    result["ipa_logits"], reference["ipa_logits"], rtol=0, atol=0
  )
  result["ipa_logits"].square().sum().backward()
  assert all(tensor.grad is None for tensor in neural.values())
  assert model.acoustic_projection.weight.grad.abs().sum() > 0
  assert not result["ipa_logits"][~mask].any()
  assert all(not gate[:, 1].any() for gate in result["acoustic_gates"].values())
  with torch.no_grad():
    model.acoustic_projection.weight += 0.1
  model.zero_grad()
  output = model(neural, mask, acoustic=(features, availability, rel))
  output["ipa_logits"].square().sum().backward()
  assert any(
    p.grad is not None and p.grad.abs().sum() > 0
    for p in model.acoustic_encoder.parameters()
  )
  empty = model(
    neural, mask, acoustic=(features * float("nan"), ~availability & False, rel)
  )
  torch.testing.assert_close(empty["ipa_logits"], reference["ipa_logits"])


def test_cache_invalidates_config_and_streams_under_budget(tmp_path):
  raw = extract(_tone(225), 16000)
  aligned = align(raw, [0.02, 0.04], [True, True])
  cache = AcousticCache(tmp_path, {"hop": 0.01})
  key = {"source": "fixture", "native_crop": [0, 4800], "grid": [0.02, 0.04]}
  cache.get(key, lambda: (raw, aligned))
  loaded = cache.get(key, lambda: pytest.fail("cache hit recomputed features"))
  np.testing.assert_array_equal(loaded[1].values, aligned.values)
  stale = AcousticCache(tmp_path, {"hop": 0.02}, maximum_bytes=1)
  assert not stale.path(key).exists()
  stale.get(key, lambda: (raw, aligned))
  assert stale.streamed == 1 and stale.writes == 0
  path = cache.path(key)
  path.write_bytes(path.read_bytes() + b"corruption")
  with pytest.raises(ValueError, match="Corrupt"):
    cache.get(key, lambda: (raw, aligned))


def test_feature_metrics_coverage_and_ctc_beam_timing():
  scored = {"utt_id": "ok", "recording_cluster": "x", **score_tokens(["g"], ["ɡ"])}
  bad = {"utt_id": "bad", "recording_cluster": "y", **score_tokens(["🦜"], ["a"])}
  report = summarize([scored, bad])
  assert scored["per"] == 0 and scored["fed"] == 0
  assert bad["fed"] is None
  assert report["feature_coverage"]["reference_phones_scored"] == 1
  assert report["unsupported_ipa"] == ["🦜"]
  compare = paired([scored, bad], [scored, bad], repetitions=5, seed=0)
  assert compare["per"]["clusters"] == 2 and compare["pfer"]["matched_examples"] == 1
  centers = np.array([0.01, 0.03, 0.05])
  logits = np.array([[0, 5], [5, 0], [0, 5]], dtype=float)
  timed = phone_times(logits, (1, 1), ("<blank>", "a"), 0, centers, 0.02, 0.06)
  assert [event.token for event in timed] == ["a", "a"]
  assert timed[0].end_sec < timed[1].start_sec


def _workflow(path, mode="smoke", names=None):
  return Workflow(
    SimpleNamespace(
      config="configs/phase3c/workflow.toml",
      mode=mode,
      output=str(path),
      device="cpu",
      experiment=names,
      synthetic=True,
      reference=None,
      cohort_run=None,
      neural_run=None,
      initialize_from=None,
      freeze_head=False,
      acoustic_cache_dir=None,
      reviewed=False,
      resume=False,
      dry_run=False,
      stage=None,
      recipe=None,
    )
  )


def test_smoke_resume_bundle_and_no_protected_access(tmp_path, monkeypatch):
  workflow = _workflow(tmp_path, names=["C0", "C5", "C-pm"])
  samples = workflow._samples

  def public_only(record):
    assert record["partition"] != "protected"
    return samples(record)

  monkeypatch.setattr(workflow, "_samples", public_only)
  workflow.run()
  evaluation = json.loads((tmp_path / "evaluate.json").read_text())
  assert (
    evaluation["primary_greedy_results"]["C5"]["summary"]["micro"]["pfer"] is not None
  )
  assert "known_span" in evaluation["matched_acoustic_comparisons"]["C5"]
  profile = json.loads((tmp_path / "profile.json").read_text())["measurements"]
  assert (
    abs(profile["C5"]["trainable_parameters"] - profile["C-pm"]["trainable_parameters"])
    <= 32
  )
  bundle_path = tmp_path / "bundle.pt"
  pack(tmp_path, "C5", bundle_path)
  bundle, loaded = load_bundle(bundle_path, "cpu")
  assert loaded.acoustic_spec["groups"] == MATRIX["C5"].groups
  assert bundle["context"]["normalization"]["examples"] > 0
  workflow.args.resume = True
  resumed = workflow.run()
  assert resumed["stages"]["acoustic"] == "completed"
  report = json.loads((tmp_path / "acoustic.json").read_text())
  assert report["cache_hits"] == report["examples"] and report["shards_written"] == 0
  continuation = _workflow(tmp_path, names=["C0", "C7"])
  continuation.continuation = tmp_path / "C0/checkpoints/best.pt"
  continuation.freeze_head = True
  continuation.matrix = select(["C0", "C7"], {}, continuation=True)
  model = continuation._model("C7")
  assert not any(parameter.requires_grad for parameter in model.ipa_head.parameters())
  dataset = continuation._dataset("selection", experiment="C7")
  assert continuation.verify_initial_head(
    continuation.selected["C7"],
    model,
    dataset,
    dataset.vocabulary,
    dataset.blank_id,
    None,
  )
  reuse_args = SimpleNamespace(
    **(
      vars(workflow.args)
      | {
        "output": str(tmp_path.with_name(f"{tmp_path.name}-reuse")),
        "neural_run": str(tmp_path),
        "reference": "B1-P",
        "experiment": ["C0", "C5"],
        "stage": list(Workflow.stages)[: list(Workflow.stages).index("select")],
      }
    )
  )
  reuse = Workflow(reuse_args)
  source_receipt = file_sha256(tmp_path / "workflow_state.json")
  reuse.run()
  reused = json.loads((reuse.root / "extract.json").read_text())
  assert reused["neural_cache_reused"] == str(tmp_path)
  assert not (reuse.root / "representations").exists()
  assert file_sha256(tmp_path / "workflow_state.json") == source_receipt
  assert (reuse.root / "pretrained_ctc_head.pt").is_file()


def test_real_cohort_reuses_receipt_and_keeps_protected_records_out(
  tmp_path, monkeypatch
):
  source = tmp_path / "phase3b"
  seed = _workflow(tmp_path / "fixture", names=["C0"])
  seed.evaluate_protected = True
  prepared = seed.prepare()
  atomic_write_json(source / "prepare.json", prepared)
  atomic_write_json(
    source / "workflow_state.json",
    {
      "prepare": {"sha256": file_sha256(source / "prepare.json")},
    },
  )
  args = seed.args
  args.mode = "pilot"
  args.synthetic = False
  args.cohort_run = str(source)
  args.output = str(tmp_path / "phase3c")
  workflow = Workflow(args)
  monkeypatch.setattr(
    workflow,
    "_training_geometry",
    lambda: (prepared["admission_vocabulary"], prepared["admission_blank_id"], None),
  )
  monkeypatch.setattr(
    workflow,
    "_frame_counts",
    lambda records, _: {
      row["utt_id"]: prepared["training_frame_counts"][row["utt_id"]] for row in records
    },
  )
  result = workflow.prepare()
  assert result["partitions"]["protected"] == []
  assert result["protected_identities"] == prepared["protected_identities"]
  assert len(result["partitions"]["training"]) == len(
    prepared["partitions"]["training"]
  )
  assert all(row["partition"] != "protected" for row in result["records"])
  with pytest.raises(ValueError, match="--reviewed"):
    workflow.run()
  atomic_write_json(source / "prepare.json", {**prepared, "modified": True})
  with pytest.raises(ValueError, match="receipt"):
    workflow.prepare()


def test_synthetic_diagnostic_learns_audio_only_targets(tmp_path):
  workflow = _workflow(tmp_path, "diagnostic")
  workflow.run()
  report = json.loads((tmp_path / "train.json").read_text())
  assert report["scoring_partition"] == "training_fit_only"
  control, acoustic = (report["experiments"][name] for name in ("C0", "C1"))
  assert control["optimizer_steps"] == acoustic["optimizer_steps"] == 70
  assert acoustic["best_validation_micro_per"] < control["best_validation_micro_per"]
  assert not (tmp_path / "evaluate.json").exists()


def test_robustness_recomputes_waveforms_and_reports_matched_deltas(monkeypatch):
  clean = _tone(200).astype(np.float32)
  waveforms = []

  def live(workflow, recognizer, name, model, waveform, *, purpose):
    waveforms.append(waveform)
    changed = not np.array_equal(waveform, clean)
    return {
      "phones": ["a"] if name == "C5" or not changed else ["i"],
      "acoustic_quality": {"pitch": {"mean_reliability": 0.6 if changed else 0.9}},
    }

  monkeypatch.setattr(reporting, "_live", live)
  model = torch.nn.Identity()
  workflow = SimpleNamespace(
    synthetic=False,
    config={"robustness": {"enabled": True, "conditions": ["formant=1.1"]}},
    mode_settings={"bootstrap_repetitions": 5},
    device="cpu",
    seed=7,
    _trained=lambda: ["C0", "C5"],
    _frozen_recognizer=lambda: None,
    _load_model=lambda name: model,
    _samples=lambda row: clean,
    _records=lambda: [
      {
        "utt_id": f"clip-{index}",
        "recording_cluster": f"recording-{index}",
        "partition": "development",
        "reference": ["a"],
      }
      for index in range(2)
    ],
  )
  report = reporting.robustness(workflow)
  condition = "formant=1.1"
  assert len(waveforms) == 8 and not np.array_equal(waveforms[0], waveforms[1])
  np.testing.assert_array_equal(waveforms[1], waveforms[5])
  assert report["conditions"][condition]["may_change_phones"]
  result = report["results"]["C5"][condition]
  assert result["per_degradation_minus_matched_neural_control_pp"] == -100
  assert result["pfer_degradation_minus_matched_neural_control_pp"] < 0
  assert result["four_way_feature_matched_examples"] == 2
  assert result["acoustic_reliability_delta"]["pitch"] == pytest.approx(-0.3)


@pytest.mark.integration
@pytest.mark.skipif(
  os.getenv("ACOUSTICXEUS_RUN_PHASE3C_CHECKPOINT") != "1",
  reason="requires the local pinned checkpoint",
)
def test_pinned_frozen_waveform_inference():
  recognizer = PhoneticXEUSRecognizer.load(local_files_only=True)
  recognizer.verify_checkpoint()
  recognizer._model.requires_grad_(False).eval()
  probe = recognizer.phase3_ctc_output(
    _tone(210).astype(np.float32), representations=("12", "final")
  )
  model = ConditionedModel(
    {name: values.shape[1] for name, values in probe.representations.items()},
    12,
    len(probe.vocabulary),
  ).eval()
  model.add_acoustics(
    feature_groups(Config()), select(["C7"], {}, continuation=True)["C7"], {}
  )
  result = recognize(
    _tone(210).astype(np.float32),
    recognizer,
    model,
    config=Config(),
    alignment="linear",
    stats={
      **fit(
        [],
        names=[name for group in feature_groups(Config()).values() for name in group],
      ),
    },
  )
  assert result["valid_frames"] == probe.valid_frames
  assert all(
    not param.requires_grad and param.grad is None
    for param in recognizer._model.parameters()
  )
