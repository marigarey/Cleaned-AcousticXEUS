import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.phase3.decoding import greedy_decode
from src.phase3.experiments import decode_experiment, named_experiments
from src.phase3b.data import FrameBudgetBatchSampler, collate_sequences, forward_batch
from src.phase3b.eligibility import (
  admit_training,
  evaluation_sample,
  supervision_findings,
)
from src.phase3b.model import Phase3BModel
from src.phase3b.references import fused_frame_log_probabilities
from src.phase3b.training import train_model
from src.phase3b.workflow import Workflow, _real_records


def _workflow(tmp_path, mode, experiments=None):
  return Workflow(
    SimpleNamespace(
      config="configs/phase3b/workflow.toml",
      mode=mode,
      synthetic=True,
      output=str(tmp_path),
      device="cpu",
      experiment=experiments,
      resume=False,
      dry_run=False,
      stage=None,
    )
  )


def _row(name, cohort="full_utterance", reference=("a",), **extra):
  return {
    "utt_id": name,
    "cohort": cohort,
    "reference": list(reference),
    "language": name[-1],
    "recording_cluster": name[-1],
    "duration_sec": 0.1,
    **extra,
  }


def test_quota_admission_checks_vocabulary_then_alignment():
  rows = [
    _row("bad1", reference=("g",)),
    _row("short2", reference=("a", "a")),
    _row("opaque3", reference=("unknown",)),
    _row("valid1"),
    _row("valid2"),
    _row("span1", "known_span"),
    _row("span2", "known_span"),
    _row("span3", "known_span", ("q",)),
  ]
  counts = dict.fromkeys((row["utt_id"] for row in rows), 2)
  limits = {"full_utterance": 2, "known_span": 1}
  vocabulary = ("<blank>", "a", "g", "ɡ")
  selected, report = admit_training(rows, counts, vocabulary, 0, limits, 19)
  assert {row["utt_id"] for row in selected[:2]} == {"valid1", "valid2"}
  assert len(selected) == 3 and selected[-1]["cohort"] == "known_span"
  assert report["full_utterance"]["vocabulary_compatible_examples"] == 3
  assert report["full_utterance"]["ctc_feasible_examples"] == 2
  assert report["full_utterance"]["ambiguous_phone_counts"] == {"g": 1}
  assert report["full_utterance"]["unsupported_phone_counts"] == {"unknown": 1}
  assert report["known_span"]["ctc_feasible_examples"] == 2
  assert report["full_utterance"]["rejected_by_reason"] == {
    "unsupported_or_ambiguous_phone": 2,
    "ctc_target_too_long": 1,
  }
  evaluation = evaluation_sample(rows, 4, 19)
  assert [row["cohort"] for row in evaluation].count("known_span") == 2


def test_verified_pause_rounding_and_isolation_keep_unknowns_out(tmp_path, monkeypatch):
  def archived(
    name, source, *, part="train", kind="archive", intervals=None, ref="a n"
  ):
    if intervals is None:
      intervals = [
        {"kind": "known", "phone": "a", "start_sec": 0, "end_sec": 0.04},
        {"kind": "unscored", "phone": None, "start_sec": 0.04 + 1e-6, "end_sec": 0.05},
        {"kind": "known", "phone": "n", "start_sec": 0.05, "end_sec": 0.1},
      ]
    return _row(
      name,
      source_kind=kind,
      requested_partition=part,
      intervals=intervals,
      source_sample_rate=16000,
      reference_ipa=ref,
      speaker_reliable=False,
      archived_interval_categories=["phone", "silence", "phone"],
      recording_id=source,
      source_recording_sha256=source,
      audio_sha256=name,
      decoded_pcm_fingerprint=name,
      audio_path=name,
    )

  pause = archived("pause1", "separate")
  findings, reasons = supervision_findings(pause)
  assert not reasons and findings["verified_silence_or_pause"]
  assert findings["same_native_sample_timestamp_rounding"]
  assert not findings["previous_policy_full_utterance"]
  gap = archived("gap2", "gap")
  gap["intervals"][1]["start_sec"] = 0.045
  unknown = archived("unknown3", "unknown")
  unknown["intervals"][1]["kind"] = "unknown"
  unknown["archived_interval_categories"][1] = "unknown"
  conflict = archived("conflict4", "conflict", ref="a a")
  linked_dev = archived("linked5", "shared")
  linked_test = archived("linked6", "frozen")
  monkeypatch.setattr(
    "src.phase3b.workflow.load_verified_corpus",
    lambda _: (
      [
        pause,
        gap,
        unknown,
        conflict,
        linked_dev,
        linked_test,
        archived("dev7", "shared", part="validation"),
        archived("test8", "frozen", part="test", kind="protect"),
      ],
      [],
    ),
  )
  rows, _, _, isolation, _, audit = _real_records(tmp_path / "fixture.toml", 1)
  train = [row for row in rows if row["partition"] == "training"]
  assert [row["utt_id"] for row in train if row["cohort"] == "full_utterance"] == [
    "pause1"
  ]
  assert all(row["parent_utt_id"] not in {"linked5", "linked6"} for row in train)
  assert all(
    row["reference"] in (["a"], ["n"]) for row in train if row["cohort"] == "known_span"
  )
  assert isolation["training_utterances_lost"] == 2
  assert audit["archive_findings"]["verified_silence_or_pause"] == 5
  assert {row["reason"] for row in audit["isolated_parent_dispositions"]} >= {
    "unannotated_gaps",
    "unknown_phone_intervals",
    "inconsistent_transcript",
  }


def test_readiness_blocks_tiny_pilot_and_honors_lr_overrides(tmp_path):
  workflow = _workflow(tmp_path, "pilot", ["B1", "B1-P", "B3-R"])
  workflow.config["optimization"]["experiments"] = {"B3-R": {"learning_rate": 0.0002}}
  workflow.args.stage = ["preflight", "prepare", "readiness"]
  workflow.run()
  readiness = json.loads((tmp_path / "readiness.json").read_text())
  assert not readiness["ready"]
  assert {
    name: item["learning_rate"] for name, item in readiness["experiments"].items()
  } == {
    "B1": 0.001,
    "B1-P": 0.0001,
    "B3-R": 0.0002,
  }
  with pytest.raises(ValueError, match="Training readiness failed"):
    workflow.train()


def test_span_ratio_rotates_coverage_and_keeps_long_examples():
  sampler = FrameBudgetBatchSampler(
    [11, 4, 2, 2, 2, 2],
    8,
    shuffle=True,
    seed=19,
    cohorts=["full_utterance"] * 2 + ["known_span"] * 4,
    known_spans_per_full=1,
  )
  spans = set()
  for epoch in range(2):
    batches = sampler.batches_for(epoch)
    assert [0] in batches
    indices = [index for batch in batches for index in batch]
    assert len(indices) == 4 and {0, 1} <= set(indices)
    spans.update(set(indices) - {0, 1})
  assert spans == {2, 3, 4, 5}


def test_a7_residual_preserves_float64_ties_and_extreme_logits():
  vocab = ("<blank>", "a", "n")
  a7 = named_experiments()["A7"]
  logits = {
    "12": np.array([[-1000, 1.0, 1.0 + 1e-12], [1000, -1000, -1000]]),
    "final": np.array([[-1000, 1.0, 1.0 + 1e-12], [1000, -1000, -1000]]),
  }
  mask = np.ones(2, dtype=bool)
  base = fused_frame_log_probabilities(logits, mask, a7, 0)
  assert np.isfinite(base).all()
  batch = collate_sequences(
    [
      {
        "representations": {
          name: np.ones((2, 4), dtype=np.float32) for name in ("12", "final")
        },
        "valid_mask": mask,
        "timestamps": np.array([0.0, 0.02]),
        "targets": {"residual_base_logits": base},
        "ctc_target": [2],
        "ctc_rejection": None,
        "record": _row("x"),
      }
    ]
  )
  model = Phase3BModel({"12": 4, "final": 4}, 8, 3, head_strategy="residual")
  actual = forward_batch(model, batch)["ipa_logits"][0].detach().numpy()
  expected, _ = decode_experiment(logits, vocab, 0, a7, duration_sec=0.04)
  assert np.array_equal(actual, base)
  assert (
    greedy_decode(actual, vocab, 0).frame_token_ids
    == expected.frame_token_ids
    == (2, 0)
  )


def test_epoch_zero_pretrained_checkpoint_can_win(tmp_path, monkeypatch):
  workflow = _workflow(tmp_path, "smoke", ["B1-R"])
  workflow.args.stage = ["preflight", "prepare", "readiness", "estimate", "extract"]
  workflow.run()
  train, validation = workflow._dataset("training"), workflow._dataset("selection")
  model = workflow._model("B1-R")
  original = model.ipa_head.weight.detach().clone()
  # Train normally, then make evaluation degrade after the first update.
  from src.phase3b import training

  real = training.evaluate_model
  calls = 0

  def evaluate(*args, **kwargs):
    nonlocal calls
    result = real(*args, **kwargs)
    result["summary"]["micro"]["per"] = float(calls)
    calls += 1
    return result

  monkeypatch.setattr(training, "evaluate_model", evaluate)
  result = train_model(
    model,
    train,
    validation,
    train.vocabulary,
    train.blank_id,
    tmp_path / "head",
    {
      "epochs": 3,
      "patience": 1,
      "min_optimizer_updates": 2,
    },
  )
  assert result["best_epoch"] == 0 and result["optimizer_steps"] == 2
  assert torch.equal(model.ipa_head.weight, original)
  assert (tmp_path / "head/checkpoints/initial.pt").is_file()


def test_small_corpus_diagnostic_reports_training_fit_and_learns(tmp_path):
  workflow = _workflow(tmp_path, "diagnostic")
  workflow.mode_settings.update(
    max_train_full=4,
    epochs=25,
    patience=25,
    min_optimizer_updates=10,
    readiness={"minimum_optimizer_updates": 10},
  )
  workflow.config["optimization"]["strategies"]["replacement"]["learning_rate"] = 0.03
  workflow.run()
  report = json.loads((tmp_path / "train.json").read_text())
  assert report["scoring_partition"] == "training_fit_only"
  assert set(report["experiments"]) == {"B1", "B3"}
  assert not (tmp_path / "evaluate.json").exists()
  for row in report["experiments"].values():
    initial = row["initial_validation"]
    final = row["history"][-1]
    assert final["training_fit_ctc_loss"] < initial["training_fit_ctc_loss"]
    assert row["best_validation_micro_per"] < initial["validation_micro_per"]
    assert 0 <= final["blank_posterior_mass"] <= 1
