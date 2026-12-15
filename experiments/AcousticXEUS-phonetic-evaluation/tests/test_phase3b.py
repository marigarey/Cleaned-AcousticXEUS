import json
import os
import subprocess
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.artifacts import sha256_json
from src.models.phoneticxeus import PhoneticXEUSRecognizer
from src.phase3.decoding import greedy_decode
from src.phase3.experiments import named_experiments
from src.phase3b import training
from src.phase3b.cache import (
  RepresentationCache,
  RepresentationCacheError,
  StreamingRepresentations,
  estimate_representation_storage,
)
from src.phase3b.data import (
  CachedSequenceDataset,
  FrameBudgetBatchSampler,
  collate_sequences,
  forward_batch,
)
from src.phase3b.evaluation import _to_device
from src.phase3b.experiments import EXPERIMENTS
from src.phase3b.losses import MultitaskLoss
from src.phase3b.model import Phase3BModel
from src.phase3b.references import reference_artifacts, teacher_for
from src.phase3b.targets import ArticulatorySchema, construct_frame_targets
from src.phase3b.training import sampling_weights
from src.phase3b.workflow import Workflow, _attach_intervals
from src.representations.alignment import align_to_grid


def _cached_item(frames=5):
  return {
    "utt_id": "u",
    "representations": {
      "frontend": np.ones((frames, 3), dtype=np.float32),
      "12": np.ones((frames, 4), dtype=np.float32),
      "final": np.ones((frames, 5), dtype=np.float32),
    },
    "valid_mask": np.ones(frames, dtype=bool),
    "timestamps": np.arange(frames, dtype=float) * 0.02,
    "targets": {
      "articulatory__manner": np.array([0, 0, -100, 1, 1]),
      "boundary": np.array([0, 1, np.nan, 0, 0], dtype=np.float32),
      "original_final_logits": np.zeros((frames, 4), dtype=np.float32),
    },
    "record": {"utt_id": "u", "reference": ["a", "n"]},
    "ctc_target": [1, 2],
    "ctc_rejection": None,
  }


def test_experiment_matrix_is_complete_and_controlled():
  assert list(EXPERIMENTS) == [f"B{i}" for i in range(8)]
  assert not EXPERIMENTS["B0"].trainable
  assert EXPERIMENTS["B5"].representations == ("frontend", "12", "final")
  assert EXPERIMENTS["B6"].articulatory and not EXPERIMENTS["B6"].boundary
  assert EXPERIMENTS["B7"].articulatory and EXPERIMENTS["B7"].boundary


@pytest.mark.parametrize("layers", [{"final": 5}, {"12": 4, "final": 5}])
def test_residual_output_starts_exact_and_learns(layers):
  model = Phase3BModel(layers, 8, 4, head_strategy="residual", residual_scale=0.5)
  frames = {
    key: torch.rand(2, 4, width, requires_grad=True) for key, width in layers.items()
  }
  upstream = torch.randn(2, 4, 4, requires_grad=True)
  mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
  result = model(frames, mask, pretrained_logits=upstream)["ipa_logits"]
  assert torch.equal(result[mask], upstream[mask])
  assert not result[~mask].any()
  result[mask][:, 2].sum().backward()
  assert model.ipa_head.bias.grad[2] > 0
  assert model.ipa_head.weight.grad.abs().sum() > 0
  assert upstream.grad is None and all(frame.grad is None for frame in frames.values())
  with pytest.raises(ValueError, match="frame-aligned"):
    model(frames, mask, pretrained_logits=upstream[:, :-1])


def test_pretrained_copy_uses_direct_final_features():
  original = torch.nn.Linear(5, 4)
  model = Phase3BModel({"final": 5}, 8, 4, head_strategy="pretrained")
  model.initialize_pretrained_head(original.weight, original.bias)
  frames = torch.rand(1, 2, 5)
  mask = torch.ones((1, 2), dtype=torch.bool)
  assert torch.equal(model({"final": frames}, mask)["ipa_logits"], original(frames))
  assert model.ipa_head.weight.data_ptr() != original.weight.data_ptr()
  with pytest.raises(ValueError, match="direct final"):
    Phase3BModel({"12": 5}, 8, 4, head_strategy="pretrained")


def test_teacher_kl_temperature_mask_and_gradient_isolation():
  batch = collate_sequences([_cached_item()])
  batch["mask"][0, -1] = False
  batch["input_lengths"][0] -= 1
  teacher = torch.rand((1, 5, 4), requires_grad=True)
  student = torch.rand((1, 5, 4), requires_grad=True)
  with torch.no_grad():
    teacher[0, -1] = float("nan")
  batch["frame_targets"]["teacher_log_probs"] = teacher
  outputs = {"ipa_logits": student, "articulatory_logits": {}, "boundary_logits": None}
  result = MultitaskLoss(0, posterior_weight=0.3, posterior_temperature=2)(
    outputs, batch
  )
  expected = 4 * torch.nn.functional.kl_div(
    (student[0, :4] / 2).log_softmax(-1),
    (teacher[0, :4] / 2).softmax(-1),
    reduction="batchmean",
  )
  torch.testing.assert_close(result["posterior_kl"], expected)
  result["total"].backward()
  assert teacher.grad is None and student.grad[0, -1].count_nonzero() == 0


def test_phase3a_artifacts_preserve_parameters_and_reject_beam_teacher(tmp_path):
  defaults = named_experiments()
  matrix = {
    name: {"experiment": asdict(defaults[name])} for name in ("A5", "A7", "A10")
  }
  matrix["A7"]["experiment"]["calibration"]["blank_bias"] = -0.73125
  matrix["A10"]["experiment"]["beam_width"] = 17
  path = tmp_path / "select.json"
  path.write_text(json.dumps({"selected": matrix["A10"], "matrix": matrix}))
  controls, paths = reference_artifacts({"selection_artifact": str(path)})
  via_directory, _ = reference_artifacts({}, directory=str(tmp_path))
  assert via_directory == controls
  assert paths["selection_artifact"]["sha256"]
  assert controls["A7"][0].calibration.blank_bias == -0.73125
  assert controls["A10"][0].beam_width == 17
  with pytest.raises(ValueError, match="frame posteriors"):
    teacher_for({"source": "A10"}, ["<blank>", "a"], 0, controls)
  with pytest.raises(ValueError, match="original Phase 3A"):
    teacher_for({"source": "A7"}, ["<blank>", "a"], 0, {})


def test_balanced_sampling_equalizes_group_probability():
  rows = [
    {"language": "a", "recording_cluster": "1"},
    {"language": "a", "recording_cluster": "2"},
    {"language": "b", "recording_cluster": "2"},
  ]
  assert sampling_weights(rows, "uniform") is None
  assert sampling_weights(rows, "language") == [0.25, 0.25, 0.5]
  assert sampling_weights(rows, "recording") == [0.5, 0.25, 0.25]


def test_external_teacher_checks_vocabulary_and_time_grid(tmp_path):
  vocabulary = ["a", "<blank>"]
  item = {
    "utt_id": "clip",
    "targets": {},
    "timestamps": np.array([0.02, 0.04]),
    "valid_mask": np.array([True, False]),
  }
  path = tmp_path / f"{sha256_json('clip')}.npz"
  kwargs = {
    "utt_id": item["utt_id"],
    "timestamps": item["timestamps"],
    "valid_mask": item["valid_mask"],
    "vocabulary": vocabulary,
    "blank_id": 1,
    "probabilities": np.array([[0.3, 0.7], [np.nan, np.nan]]),
  }
  np.savez(path, **kwargs)
  teacher = teacher_for(
    {"source": "external", "directory": str(tmp_path)}, vocabulary, 1, {}
  )
  np.testing.assert_allclose(np.exp(teacher(item)[0]), [0.3, 0.7])
  with pytest.raises(ValueError, match="Incompatible"):
    teacher({**item, "timestamps": np.array([0.01, 0.04])})
  np.savez(path, **{**kwargs, "vocabulary": vocabulary[::-1]})
  with pytest.raises(ValueError, match="Incompatible"):
    teacher(item)


def test_known_span_targets_follow_native_crop_across_gaps():
  parent = {
    "utt_id": "p",
    "intervals": [
      {"kind": "known", "phone": "a", "start_sec": 0.0, "end_sec": 0.1},
      {"kind": "known", "phone": "n", "start_sec": 0.2, "end_sec": 0.3},
    ],
  }
  span = {
    "utt_id": "p::known-1",
    "native_crop": [3200, 4800],
    "source_sample_rate": 16000,
    "duration_sec": 0.1,
  }
  assert [
    (row["phone"], row["start_sec"]) for row in _attach_intervals(parent, span)
  ] == [("n", 0.0)]


def test_held_out_language_does_not_enter_fitting_partitions(tmp_path):
  workflow = Workflow(
    SimpleNamespace(
      config="configs/phase3b/workflow.toml",
      mode="smoke",
      synthetic=True,
      output=str(tmp_path),
      device="cpu",
      experiment=None,
    )
  )
  workflow.config["language_transfer"]["held_out"] = ["synthetic-0"]
  prepared = workflow.prepare()
  for row in prepared["records"]:
    if row["partition"] == "development":
      assert row["language"] == "synthetic-0"
    elif row["partition"] != "protected":
      assert row["language"] != "synthetic-0"


def test_protected_identities_retained_but_records_require_opt_in(tmp_path):
  args = SimpleNamespace(
    config="configs/phase3b/workflow.toml",
    mode="smoke",
    synthetic=True,
    output=str(tmp_path),
    device="cpu",
    experiment=None,
    evaluate_protected=False,
  )
  workflow = Workflow(args)
  default = workflow.prepare()
  assert default["protected_identities"]
  assert not default["partitions"]["protected"]
  assert default["partition_report"]["protected"]["excluded_utterances"] == 3
  args.evaluate_protected = True
  authorized = Workflow(args).prepare()
  assert len(authorized["partitions"]["protected"]) == 3
  assert authorized["partition_report"]["protected"]["admitted_utterances"] == 3


def test_accumulation_resume_matches_uninterrupted_dropout_training(
  tmp_path, monkeypatch
):
  rows = [
    {
      "utt_id": str(index),
      "reference": ["a", "n"],
      "cohort": "full_utterance",
      "language": "fixture",
      "recording_cluster": str(index),
      "duration_sec": 0.1,
    }
    for index in range(5)
  ]
  cache = StreamingRepresentations(
    rows,
    lambda row: {**_cached_item(), "utt_id": row["utt_id"]},
    identity={"fixture": "resume"},
    frame_counts={row["utt_id"]: 5 for row in rows},
  )
  vocab = ("<blank>", "a", "n", "t")
  settings = {
    "frame_budget": 5,
    "epochs": 2,
    "gradient_accumulation": 2,
    "checkpoint_every_optimizer_steps": 1,
  }

  def run(root, resume=False):
    torch.manual_seed(44)
    return training.train_model(
      Phase3BModel({"final": 5}, 8, 4, dropout=0.4),
      CachedSequenceDataset(rows, cache, vocab, 0),
      CachedSequenceDataset(rows[:1], cache, vocab, 0),
      vocab,
      0,
      root,
      settings,
      resume=resume,
    )

  uninterrupted = tmp_path / "uninterrupted"
  interrupted = tmp_path / "interrupted"
  result = run(uninterrupted)
  assert result["planned_batches_per_epoch"] == [5, 5]
  assert result["planned_optimizer_steps"] == result["optimizer_steps"] == 6
  recorder = training.save_checkpoint

  def interrupt(path, payload):
    recorder(path, payload)
    if path.name == "latest.pt" and payload["sampler"]["next_batch"] == 2:
      raise KeyboardInterrupt

  with monkeypatch.context() as context:
    context.setattr(training, "save_checkpoint", interrupt)
    with pytest.raises(KeyboardInterrupt):
      run(interrupted)
  resumed = run(interrupted, resume=True)
  assert resumed["optimizer_steps"] == result["optimizer_steps"]
  expected = torch.load(uninterrupted / "checkpoints/latest.pt", weights_only=False)
  observed = torch.load(interrupted / "checkpoints/latest.pt", weights_only=False)
  for key in ("model", "optimizer", "scheduler", "sampler"):
    torch.testing.assert_close(observed[key], expected[key], rtol=0, atol=0)
  assert torch.equal(observed["rng"]["torch"], expected["rng"]["torch"])


def test_auto_streams_entire_admitted_corpus_when_budget_exceeded(tmp_path):
  command = SimpleNamespace(
    config="configs/phase3b/workflow.toml",
    mode="smoke",
    synthetic=True,
    output=str(tmp_path),
    device="cpu",
    experiment=["B1"],
    resume=False,
    dry_run=False,
    stage=["preflight", "prepare", "estimate", "extract", "train"],
  )
  workflow = Workflow(command)
  workflow.config["cache"]["maximum_bytes"] = 1
  workflow.run()
  prepared = json.loads((tmp_path / "prepare.json").read_text())
  estimate = json.loads((tmp_path / "estimate.json").read_text())
  extract = json.loads((tmp_path / "extract.json").read_text())
  result = json.loads((tmp_path / "train.json").read_text())["experiments"]["B1"]
  assert estimate["storage"] == extract["storage"] == "stream"
  assert len(prepared["records"]) == 27
  assert estimate["examples"] == 24
  assert estimate["training_storage_by_cohort"]["known_span"]["extracted_examples"] == 0
  assert not (tmp_path / "representations").exists()
  assert extract["measured_compressed_shard_bytes"] == 0
  assert extract["forward_calls_this_invocation"] == 0
  expected = [
    row
    for row in prepared["records"]
    if row["partition"] == "training" and row["cohort"] == "full_utterance"
  ]
  assert sum(result["history"][0]["sampled_languages"].values()) == len(expected)
  cache = workflow._cache()
  with pytest.raises(KeyError):
    cache.read(prepared["protected_identities"][0]["utt_id"])


def test_real_extraction_counts_probe_and_sampled_baseline_forwards(
  tmp_path, monkeypatch
):
  args = SimpleNamespace(
    config="configs/phase3b/workflow.toml",
    mode="pilot",
    synthetic=False,
    output=str(tmp_path),
    device="cpu",
    experiment=["B1"],
    recipe=None,
    resume=False,
  )
  vocabulary = ("<blank>", "a", "n")
  calls = {"observe": 0, "transcribe": 0}

  def observe(audio, representations, **_kwargs):
    calls["observe"] += 1
    frames = 1 + (len(audio) - 400) // 320
    logits = np.tile([0.0, 1.0, 0.0], (frames, 1)).astype(np.float32)
    return SimpleNamespace(
      vocabulary=vocabulary,
      blank_id=0,
      representations={layer: np.ones((frames, 7)) for layer in representations},
      logits=dict.fromkeys(("4", "8", "12", "final"), logits),
      valid_mask=np.ones(frames, dtype=bool),
      frame_timestamps_sec=(200 + np.arange(frames) * 320) / 16000,
    )

  def transcribe(_samples):
    calls["transcribe"] += 1
    return SimpleNamespace(raw_phones="a", processed_ipa="a")

  recognizer = SimpleNamespace(
    _model=torch.nn.Linear(1, 1),
    verify_checkpoint=lambda: "fixture-checkpoint",
    ctc_diagnostic_spec=lambda: {
      "stride_samples": 320,
      "receptive_field_samples": 400,
      "sampling_rate": 16000,
    },
    phase3_ctc_output=observe,
    transcribe=transcribe,
  )
  monkeypatch.setattr(PhoneticXEUSRecognizer, "load", lambda **_kwargs: recognizer)
  monkeypatch.setattr(
    "src.phase3b.workflow.sf.info",
    lambda _path: SimpleNamespace(samplerate=16000, frames=1600),
  )
  monkeypatch.setattr("src.phase3b.workflow._audio", lambda _row: np.zeros(1600))
  rows = [
    {
      "utt_id": str(index),
      "language": str(index % 2),
      "partition": "development",
      "cohort": "full_utterance",
      "audio_path": "fixture",
      "source_sample_rate": 16000,
      "duration_sec": 0.1,
      "recording_cluster": str(index),
      "intervals": [],
    }
    for index in range(5)
  ]
  (tmp_path / "prepare.json").write_text(
    json.dumps(
      {
        "records": rows,
        "articulatory_schema": {},
        "dataset_fingerprint": "fake",
      }
    )
  )
  workflow = Workflow(args)
  workflow.config["cache"]["baseline_validation_examples"] = 2
  estimate = workflow.estimate()
  assert estimate["dimensions"] == {"frontend": 7, "12": 7, "final": 7}
  assert estimate["vocabulary_size"] == 3
  (tmp_path / "estimate.json").write_text(json.dumps(estimate))
  result = workflow.extract()
  assert len(result["baseline_validation_ids"]) == 2
  assert calls == {"observe": 6, "transcribe": 2}
  assert workflow.backbone_forwards == {
    "geometry_probe": 1,
    "representation": 5,
    "baseline_validation": 2,
  }
  (tmp_path / "extract.json").write_text(json.dumps(result))
  args.resume = True
  resumed = workflow.extract()
  assert resumed["baseline_validation_reused"]
  assert calls == {"observe": 6, "transcribe": 2}


@pytest.mark.integration
@pytest.mark.skipif(
  os.getenv("ACOUSTICXEUS_RUN_PHASE3B_CHECKPOINT") != "1",
  reason="requires the locally cached pinned checkpoint and explicit opt-in",
)
def test_phase3b_real_checkpoint_alignment_and_frozen_update(tmp_path, monkeypatch):
  device = os.getenv("ACOUSTICXEUS_PHASE3B_TEST_DEVICE", "cpu")
  args = SimpleNamespace(
    config="configs/phase3b/workflow.toml",
    mode="pilot",
    synthetic=False,
    output=str(tmp_path),
    device=device,
    experiment=["B1-P", "B3-R"],
    recipe=None,
  )
  workflow = Workflow(args)
  recognizer = workflow._frozen_recognizer()

  def backbone_digest():
    digest = sha256()
    for name, tensor in recognizer._model.state_dict().items():
      digest.update(name.encode())
      data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
      digest.update(data)
    return digest.hexdigest()

  before = backbone_digest()
  samples = np.random.default_rng(3301).normal(0, 0.05, 4811).astype(np.float32)
  row = {
    "utt_id": "fixture",
    "partition": "development",
    "audio_path": "fixture.wav",
    "duration_sec": len(samples) / 16000,
    "source_sample_rate": 16000,
    "recording_cluster": "fixture",
    "language": "fixture",
    "cohort": "full_utterance",
    "intervals": [],
  }
  monkeypatch.setattr("src.phase3b.workflow._audio", lambda _row: samples)
  monkeypatch.setattr(
    "src.phase3b.workflow.sf.info",
    lambda _path: SimpleNamespace(samplerate=16000, frames=len(samples)),
  )
  (tmp_path / "prepare.json").write_text(
    json.dumps(
      {
        "records": [row],
        "articulatory_schema": {},
        "dataset_fingerprint": "integration",
      }
    )
  )
  estimate = workflow.estimate()
  assert estimate["vocabulary_size"] == len(recognizer.vocabulary)
  (tmp_path / "estimate.json").write_text(json.dumps(estimate))
  report = workflow.extract()
  assert workflow.backbone_forwards == {
    "geometry_probe": 1,
    "representation": 1,
    "baseline_validation": 1,
  }
  codec = report["codec"]
  (tmp_path / "extract.json").write_text(json.dumps(report))
  item = workflow._cache().read(row["utt_id"])
  assert len(item["timestamps"]) == estimate["frame_counts"]["fixture"]
  assert np.allclose(np.diff(item["timestamps"]), estimate["stride_samples"] / 16000)
  assert all(
    len(values) == len(item["timestamps"])
    for values in item["representations"].values()
  )
  vocab, blank = tuple(codec["vocabulary"]), codec["blank_id"]
  token = next(
    index
    for index, phone in enumerate(vocab)
    if index != blank and not phone.startswith("<")
  )
  batch = collate_sequences(
    [{**item, "record": row, "ctc_target": [token], "ctc_rejection": None}]
  )
  copied = workflow._model("B1-P").eval()
  head = torch.load(Path(tmp_path / "pretrained_ctc_head.pt"), weights_only=True)
  assert tuple(head["vocabulary"]) == vocab and head["blank_id"] == blank
  copied.initialize_pretrained_head(head["weight"], head["bias"])
  original = batch["frame_targets"]["original_final_logits"]
  copied_logits = forward_batch(copied, batch)["ipa_logits"].detach()
  torch.testing.assert_close(copied_logits, original, rtol=1e-4, atol=1e-4)
  assert greedy_decode(copied_logits[0].numpy(), vocab, blank).tokens == (
    greedy_decode(original[0].numpy(), vocab, blank).tokens
  )
  model = workflow._model("B3-R").to(device)
  optimizer = torch.optim.AdamW(model.parameters())
  batch = _to_device(batch, device)
  output = forward_batch(model, batch)
  assert torch.equal(output["ipa_logits"].cpu(), original)
  loss = MultitaskLoss(blank)(output, batch)["total"]
  loss.backward()
  optimizer.step()
  assert model.ipa_head.weight.count_nonzero()
  assert all(
    not parameter.requires_grad and parameter.grad is None
    for parameter in recognizer._model.parameters()
  )
  assert backbone_digest() == before


def test_representation_cache_checksum_budget_and_storage(tmp_path):
  cache = RepresentationCache(tmp_path / "cache", identity={"fixture": 1})
  reps = {"final": np.arange(12, dtype=np.float32).reshape(3, 4)}
  cache.write(
    "u",
    reps,
    np.ones(3, dtype=bool),
    np.arange(3) * 0.02,
    {"source": "fixture"},
    boundary=np.array([0, 1, 0], dtype=np.float32),
  )
  assert cache.has_valid("u")
  np.testing.assert_array_equal(
    cache.read("u")["representations"]["final"], reps["final"]
  )
  with cache.path("u").open("ab") as handle:
    handle.write(b"corrupt")
  assert not cache.has_valid("u")
  with pytest.raises(RepresentationCacheError, match="corrupt"):
    cache.read("u")
  with pytest.raises(RepresentationCacheError, match="identity"):
    RepresentationCache(tmp_path / "cache", identity={"fixture": 2})
  limited = RepresentationCache(
    tmp_path / "limited", identity={"fixture": 1}, maximum_bytes=1
  )
  with pytest.raises(RepresentationCacheError, match="budget"):
    limited.write("u", reps, np.ones(3, dtype=bool), np.arange(3) * 0.02, {})
  estimate = estimate_representation_storage(10, {"a": 3, "b": 5}, examples=2)
  assert estimate["representation_bytes"] == 10 * 8 * 4
  assert estimate["total_bytes"] > estimate["representation_bytes"]


def test_auxiliary_targets_mask_unknown_overlap_and_crop_edges():
  schema = ArticulatorySchema.from_phones(["a", "n", "not-ipa"])
  timestamps = np.arange(1, 10) * 0.02
  intervals = [
    {"kind": "known", "phone": "a", "start_sec": 0, "end_sec": 0.1},
    {"kind": "known", "phone": "n", "start_sec": 0.1, "end_sec": 0.18},
  ]
  targets = construct_frame_targets(
    timestamps, intervals, schema, boundary_tolerance_sec=0.021
  )
  assert np.isnan(targets["boundary"][timestamps >= 0.18]).all()
  assert targets["boundary"][np.argmin(abs(timestamps - 0.1))] == 1
  assert targets["boundary"][0] == 0  # crop/utterance edge is not a boundary
  assert all(
    values.dtype == np.int64
    for name, values in targets.items()
    if name.startswith("articulatory__")
  )
  overlapping = construct_frame_targets(
    timestamps,
    intervals
    + [{"kind": "unknown", "phone": None, "start_sec": 0.04, "end_sec": 0.08}],
    schema,
  )
  assert (
    overlapping["phone_owner"][(timestamps >= 0.04) & (timestamps < 0.08)] == -1
  ).all()


def test_alignment_never_interpolates_invalid_or_missing_frames():
  values = np.arange(6, dtype=np.float32).reshape(3, 2)
  source_times = np.array([0.01, 0.03, 0.05])
  target_times = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
  aligned, valid = align_to_grid(
    values,
    source_times,
    np.array([True, False, True]),
    target_times,
    np.ones(5, dtype=bool),
    maximum_distance=0.011,
  )
  assert valid.tolist() == [True, True, False, True, True]
  assert not aligned[~valid].any()
  assert np.array_equal(aligned[0], values[0])


def test_batching_model_masks_and_multitask_loss_gradients():
  first = _cached_item()
  second = _cached_item(5)
  second["utt_id"] = second["record"]["utt_id"] = "v"
  batch = collate_sequences([first, second])
  schema = ArticulatorySchema({"manner": ("nasal", "vowel")})
  model = Phase3BModel(
    {"frontend": 3, "12": 4, "final": 5},
    8,
    4,
    articulatory_schema=schema,
    boundary=True,
    temporal_kernel_size=3,
  )
  inputs = {
    name: value.clone().requires_grad_(True)
    for name, value in batch["representations"].items()
  }
  output = model(
    inputs,
    batch["mask"],
    timestamps={name: batch["timestamps"] for name in inputs},
  )
  losses = MultitaskLoss(0)(output, batch)
  assert torch.isfinite(losses["total"])
  assert losses["articulatory_targets"] == 8
  assert losses["boundary_targets"] == 8
  losses["total"].backward()
  assert all(value.grad is None for value in inputs.values())
  assert any(parameter.grad is not None for parameter in model.parameters())


def test_missing_auxiliary_supervision_and_ctc_repeat_guard():
  item = _cached_item()
  item["targets"] = {}
  batch = collate_sequences([item])
  model = Phase3BModel({"final": 5}, 8, 4, boundary=True)
  output = model(
    batch["representations"],
    batch["mask"],
    timestamps={"final": batch["timestamps"]},
  )
  losses = MultitaskLoss(0)(output, batch)
  assert losses["articulatory_targets"] == losses["boundary_targets"] == 0
  assert torch.isfinite(losses["total"])
  batch["targets"] = torch.tensor([1, 1, 1])
  batch["target_lengths"] = torch.tensor([3])
  batch["input_lengths"] = torch.tensor([4])
  with pytest.raises(ValueError, match="Infeasible"):
    MultitaskLoss(0)(output, batch)


def test_frame_budget_batching_is_deterministic_and_bounded():
  sampler = FrameBudgetBatchSampler([9, 5, 4, 2], 12, shuffle=True, seed=7)
  batches = list(sampler)
  assert sorted(index for batch in batches for index in batch) == [0, 1, 2, 3]
  assert all(
    max([9, 5, 4, 2][index] for index in batch) * len(batch) <= 12 for batch in batches
  )
  assert batches == list(
    FrameBudgetBatchSampler([9, 5, 4, 2], 12, shuffle=True, seed=7)
  )


def test_synthetic_phase3b_workflow_all_experiments_and_resume(tmp_path):
  output = tmp_path / "smoke"
  command = [
    sys.executable,
    "-m",
    "src.phase3b.workflow",
    "--mode",
    "smoke",
    "--output",
    str(output),
  ]
  environment = {**os.environ, "MPLCONFIGDIR": str(tmp_path / "matplotlib")}
  first = subprocess.run(
    command, check=True, capture_output=True, text=True, env=environment
  )
  assert set(json.loads(first.stdout)["stages"].values()) == {"completed"}
  for name in (
    "preflight",
    "prepare",
    "estimate",
    "extract",
    "train",
    "selection",
    "calibration",
    "evaluate",
    "robustness",
    "profile",
    "synthesis",
  ):
    assert (output / f"{name}.json").is_file()
  assert (output / "phase3b_report.md").is_file()
  assert (output / "training_metrics.jsonl").is_file()
  assert set(json.loads((output / "train.json").read_text())["experiments"]) == set(
    EXPERIMENTS
  )
  evaluation = json.loads((output / "evaluate.json").read_text())
  assert set(evaluation["primary_greedy_results"]) == set(EXPERIMENTS)
  assert evaluation["partition"] == "development"
  resumed = subprocess.run(
    command + ["--resume"],
    check=True,
    capture_output=True,
    text=True,
    env=environment,
  )
  statuses = json.loads(resumed.stdout)["stages"]
  assert statuses["extract"] == "completed"
  assert set(statuses.values()) <= {"completed", "resumed"}


def test_synthetic_head_and_span_ablations(tmp_path):
  experiments = (
    "B1-P",
    "B1-R",
    "B3-R",
    "B3-R-KL",
    "B3-R-SPAN",
    "B3-R-A7",
    "B3-R-A7-SPAN",
  )
  command = [
    sys.executable,
    "-m",
    "src.phase3b.workflow",
    "--output",
    str(tmp_path),
  ]
  for name in experiments:
    command.extend(["--experiment", name])
  subprocess.run(
    command,
    check=True,
    text=True,
    capture_output=True,
    env={**os.environ, "MPLCONFIGDIR": str(tmp_path / "matplotlib")},
  )
  training = json.loads((tmp_path / "train.json").read_text())["experiments"]
  assert all(row["initial_pretrained_equivalence_checked"] for row in training.values())
  assert training["B3-R"]["history"][0]["training"]["posterior_kl"] == 0
  assert training["B3-R-KL"]["posterior_regularization"]["weight"] > 0
  assert np.isfinite(training["B3-R-KL"]["history"][0]["training"]["posterior_kl"])
  evaluation = json.loads((tmp_path / "evaluate.json").read_text())
  baseline = evaluation["primary_greedy_results"]["B0"]
  assert baseline["summary"]["micro"]["pfer"] is not None
  assert baseline["summary"]["micro"]["fed"] is not None
  membership = [row["utt_id"] for row in baseline["rows"]]
  assert set(baseline["per_cohort"]) == {"full_utterance", "known_span"}
  for name, value in evaluation["reference_controls"].items():
    assert value["status"] == "scored", name
    assert [row["utt_id"] for row in value["rows"]] == membership
  assert evaluation["ablation_comparisons"]["B3-R-SPAN"]["control"] == "B3-R"
  assert evaluation["ablation_comparisons"]["B3-R-A7-SPAN"]["control"] == "B3-R-A7"
  assert training["B3-R-A7"]["initial_validation"]["epoch"] == 0
  report = json.loads((tmp_path / "readiness.json").read_text())
  assert report["experiments"]["B3-R-A7-SPAN"]["first_epoch_draws_by_cohort"] == {
    "full_utterance": 9,
    "known_span": 9,
  }
  assert set(evaluation["language_analysis_vs_B0"]) == set(experiments)
