from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from src.audio import load_audio
from src.datasets.manifest import (
  ManifestRecord,
  audio_sha256,
  load_manifest,
  write_manifest,
)
from src.datasets.partial_reference import build_benchmark, write_rows
from src.diagnostics import context_experiment
from src.diagnostics.context_audio import (
  Condition,
  Target,
  build_conditions,
  target_waveform_difference,
  verified_target,
)
from src.diagnostics.context_experiment import Inputs
from src.diagnostics.context_reporting import paired_intervals
from src.diagnostics.ctc_context import (
  analyze_logits,
  filter_emissions,
  frame_centers,
  greedy_runs,
  validate_decode,
)
from src.models.base import Transcription

SPEC = {
  "blank_id": 1,
  "blank_token": "<blank>",
  "stride_samples": 320,
  "receptive_field_samples": 400,
  "sampling_rate": 16000,
  "frontend_normalizes_waveform": True,
  "waveform_layer_norm_eps": 1e-5,
}
VOCAB = ("a", "<blank>", "b", "<noise>")


def test_actual_frame_grid_and_greedy_blank_and_postprocessing():
  samples = 400 + 320 * 5 + 9
  times = frame_centers(6, samples, SPEC)
  np.testing.assert_allclose(times, [0.0125, 0.0325, 0.0525, 0.0725, 0.0925, 0.1125])
  with pytest.raises(ValueError, match="frontend"):
    frame_centers(7, samples, SPEC)
  ids = np.array([0, 0, 1, 0, 3, 2])
  timed = greedy_runs(ids, times, VOCAB, 1, 0.02, samples / 16000)
  validate_decode(timed, Transcription(raw_phones="a/a/<noise>/b", processed_ipa="aab"))
  assert timed[0].start_sec == pytest.approx(0.0025)
  assert timed[0].end_sec == pytest.approx(0.0425)
  with pytest.raises(RuntimeError, match="disagrees"):
    validate_decode(timed, Transcription("a", "a"))


def test_masked_decoding_cannot_credit_external_emissions():
  samples = np.zeros(400 + 320 * 6, dtype=np.float32)
  logits = np.full((7, 4), -10.0)
  # 'a' is completely outside. 'b' straddles the left boundary. The only
  # fully contained raw token is a special token removed by upstream cleanup.
  logits[np.arange(7), [0, 2, 2, 2, 3, 1, 0]] = 10.0
  target = Target(
    samples, samples, 16000, 0, 100, 0, ("a", "b"), ((0, 0.03), (0.03, 0.063)), 0
  )
  condition = Condition("real", samples, 0.041, 0.104)
  result = analyze_logits(logits, SPEC, VOCAB, condition, target)
  strict = result["scores"]["full_contained"]
  assert strict["deletion"] == 2 and strict["postprocessing_empty"]
  assert result["scores"]["target_frames"]["deletion"] == 1
  assert result["scores"]["full_midpoint"]["deletion"] == 1
  assert result["outside_emissions"] == 2 and result["crossing_emissions"] == 1
  assert (
    sum(p["frames"] for p in result["reference_phone_support"])
    == result["target_frames"]
  )
  assert result["mean_blank_probability"] < 0.001
  timed = greedy_runs(
    np.ones(7, dtype=int),
    frame_centers(7, len(samples), SPEC),
    VOCAB,
    1,
    0.02,
    len(samples) / 16000,
  )
  assert not any(filter_emissions(timed, 0.041, 0.104))


@pytest.fixture
def cohort_fixture(tmp_path):
  rate = 11025
  source = (0.1 * np.sin(2 * np.pi * np.arange(rate) * 130 / rate)).astype(np.float32)
  audio = tmp_path / "parent.wav"
  wavfile.write(audio, rate, source)
  frozen = tmp_path / "frozen.jsonl"
  parent_id = "parent"
  write_manifest(
    [
      ManifestRecord(parent_id, audio.name, "doreco", "toy", "speaker", "test", None, 1)
    ],
    frozen,
  )
  phones = [
    (0, 0.14, "<unk>"),
    (0.14, 0.24, "a"),
    (0.24, 0.37, "b"),
    (0.37, 1, "<unk>"),
  ]
  original, mapped, raw = [], [], []
  source_offset = 2.0
  for start, end, token in phones:
    timing = {"start_seconds": start, "end_seconds": end}
    original.append({**timing, "label": token})
    mapped.append(
      {
        **timing,
        "label": {
          "original": token,
          "category": "unknown" if token == "<unk>" else "phone",
          "tokenization": {"tokens": [{"kind": "segment", "text": token}]},
        },
      }
    )
    raw.append(
      {
        "row": {
          "start": str(start + source_offset),
          "end": str(end + source_offset),
          "ph": token,
        }
      }
    )
  frozen_hash = audio_sha256(frozen)
  export = tmp_path / "export.jsonl"
  write_rows(
    export,
    [
      {
        "schema": "wav2ipa-doreco-supervision-v1",
        "frozen_manifest_sha256": frozen_hash,
        "wav2ipa_manifest_fingerprint": "b" * 64,
        "utt_id": parent_id,
        "audio_sha256": audio_sha256(audio),
        "recording_id": "recording",
        "source_recording_sha256": "c" * 64,
        "source_annotation_sha256": "d" * 64,
        "sample_rate": rate,
        "source_start_sample": 2 * rate,
        "source_end_sample": 3 * rate,
        "source_recording_frames": 10 * rate,
        "timestamp_coordinate_system": "frozen_clip_seconds",
        "source_phone_rows": raw,
        "speaker_id": "speaker",
        "language": "toy",
        "supervision": {
          "example_id": parent_id,
          "phone_annotations": {"annotations": original},
          "harmonized_labels": {"phones": mapped},
        },
      }
    ],
  )
  root = tmp_path / "benchmark"
  build_benchmark(
    frozen, export, root, expected_frozen_sha256=frozen_hash, audio_encoding="pcm16"
  )
  spans = root / "spans.jsonl"
  (span,) = load_manifest(spans)
  pilot = tmp_path / "pilot.jsonl"
  write_rows(pilot, [{"utt_id": span.utt_id, "audio_sha256": span.audio_sha256}])
  return Inputs(
    spans, root / "span_lineage.jsonl", frozen, root / "partial.jsonl", pilot
  )


def test_native_coordinates_pcm_and_matched_available_context(cohort_fixture):
  import json

  (span,) = load_manifest(cohort_fixture.spans)
  (parent,) = load_manifest(cohort_fixture.frozen_parent)
  lineage = json.loads(cohort_fixture.lineage.read_text())
  partial = json.loads(cohort_fixture.partial_parent.read_text())
  span_path = cohort_fixture.spans.parent / span.audio_path
  parent_path = cohort_fixture.frozen_parent.parent / parent.audio_path
  target = verified_target(
    span,
    span_path,
    lineage,
    parent,
    parent_path,
    partial,
    audio_sha256(cohort_fixture.frozen_parent),
  )
  assert 0 < target.quantization_error <= 0.5 / 32768
  with pytest.raises(ValueError, match="coordinates"):
    verified_target(
      span,
      span_path,
      {**lineage, "source_start_sample": 0},
      parent,
      parent_path,
      partial,
      audio_sha256(cohort_fixture.frozen_parent),
    )
  base, all_conditions = build_conditions(
    target, [50, 100, 250, 500], fixed_silence_sec=2
  )
  np.testing.assert_array_equal(base, load_audio(span_path).samples)
  conditions = {c.name: c for c in all_conditions}
  for ms in [50, 100, 250, 500]:
    real, silence = (conditions[f"{kind}_{ms}ms"] for kind in ("real", "silence"))
    assert (len(real.samples), real.target_start_sec) == (
      len(silence.samples),
      silence.target_start_sec,
    )
    assert target_waveform_difference(real, base)["max_abs"] == 0
    assert target_waveform_difference(silence, base)["max_abs"] == 0
  assert conditions["real_500ms"].left_native_samples == target.start
  assert conditions["full_parent"].target_start_sec == target.start / target.native_rate
  assert len(conditions["fixed_silence"].samples) == 32000


class FixtureRecognizer:
  vocabulary = VOCAB
  metadata = SimpleNamespace(
    device="cpu", config_sha256="e" * 64, vocabulary_sha256="f" * 64
  )

  def ctc_diagnostic_spec(self):
    return SPEC

  def verify_checkpoint(self):
    return "a" * 64

  def diagnostic_ctc_logits(
    self, waveform, *, validate_transcription, target_normalization_samples
  ):
    frame_count = 1 + (len(waveform) - 400) // 320
    logits = np.zeros((frame_count, len(VOCAB)), dtype=np.float32)
    logits[:, 1] = 1
    logits[2, 0] = 4
    layers = dict.fromkeys(("4", "8", "12", "final"), logits)
    return layers, Transcription("a", "a") if validate_transcription else None


def test_smoke_end_to_end_and_resume(tmp_path, monkeypatch, cohort_fixture):
  monkeypatch.setattr(
    context_experiment, "recognizer_from_config", lambda _: FixtureRecognizer()
  )
  monkeypatch.setattr(context_experiment, "configure_caches", lambda _: None)
  config = {
    "experiment": {
      "extensions_ms": [50, 250],
      "fixed_silence_sec": 2,
      "normalization_control_ms": 250,
      "silence_threshold": 0.001,
      "decode_validation_spans": 1,
      "bootstrap_repetitions": 10,
      "archive_all_logits": True,
      "seed": 0,
    }
  }
  root = tmp_path / "diagnostic"
  result = context_experiment.run(
    cohort_fixture, config, root, cohort="pilot", smoke_limit=1
  )
  assert result["upstream_validated_condition_rows"] == 7
  assert result["inference_this_invocation"]["forward_calls"] == 9
  assert (root / "context-balanced_pilot_smoke.svg").is_file()
  summary = result["cohorts"]["balanced_pilot_smoke"]
  assert set(summary["conditions"]["original"]["layers"]) == {"4", "8", "12", "final"}
  assert "real_250ms minus silence_250ms" in summary["paired_effects"]
  resumed = context_experiment.run(
    cohort_fixture, config, root, cohort="pilot", smoke_limit=1, resume=True
  )
  assert resumed["inference_this_invocation"]["forward_calls"] == 0
  assert result["cohorts"] == resumed["cohorts"]


def test_phase3_verified_corpus_uses_frozen_parent_and_span_lineage(
  tmp_path, cohort_fixture
):
  import json
  from dataclasses import replace

  from src.phase3.corpus import load_verified_corpus, split_development

  (parent,) = load_manifest(cohort_fixture.frozen_parent)
  export = tmp_path / "export.jsonl"
  parent_evidence = json.loads(export.read_text())
  dev_manifest = tmp_path / "dev.jsonl"
  dev_archive = tmp_path / "dev-supervision.jsonl"
  rate, signal = wavfile.read(tmp_path / parent.audio_path)
  pairs = [
    (replace(parent, utt_id="protected-alias", split="validation"), parent_evidence),
  ]
  for i in range(3):
    clip = tmp_path / f"dev-{i}.wav"
    wavfile.write(clip, rate, np.roll(signal, 10 + i))
    record = replace(
      parent,
      utt_id=f"dev-{i}",
      audio_path=clip.name,
      speaker_id=f"independent-{i}",
      split="validation",
    )
    evidence = {
      **parent_evidence,
      "recording_id": f"recording-dev-{i}",
      "audio_sha256": audio_sha256(clip),
      "source_recording_sha256": f"{i + 20:064x}",
      "speaker_id": record.speaker_id,
    }
    pairs.append((record, evidence))
  write_manifest([row for row, _ in pairs], dev_manifest)
  write_rows(
    dev_archive,
    [
      {
        **evidence,
        "frozen_manifest_sha256": audio_sha256(dev_manifest),
        "utt_id": record.utt_id,
        "supervision": {**evidence["supervision"], "example_id": record.utt_id},
      }
      for record, evidence in pairs
    ],
  )
  recipe = tmp_path / "phase3.toml"
  recipe.write_text(
    f"""
[[sources]]
kind = "archive"
manifest = "{dev_manifest}"
supervision = "{dev_archive}"
[[sources]]
kind = "protect"
manifest = "{cohort_fixture.frozen_parent}"
supervision = "{export}"
[[sources]]
kind = "recovered"
manifest = "{cohort_fixture.spans}"
lineage = "{cohort_fixture.lineage}"
partial = "{cohort_fixture.partial_parent}"
frozen_parent = "{cohort_fixture.frozen_parent}"
""",
    encoding="utf-8",
  )
  rows, identities = load_verified_corpus(recipe)
  assert [item["kind"] for item in identities] == ["archive", "protect", "recovered"]
  partitions, exclusions = split_development(rows, seed=1, fraction=0.5)
  assert exclusions["protected_component_rows"] == 3
  clips = sum(partitions.values(), [])
  assert len(clips) == 3 and all(row["cohort"] == "known_span" for row in clips)
  assert all(row["reference"] == ["a", "b"] for row in clips)
  assert all(
    row["native_crop"] == [round(0.14 * rate), round(0.37 * rate)] for row in clips
  )
  frozen, frozen_ids = load_verified_corpus(recipe, frozen_only=True)
  assert len(frozen) == 2 and frozen_ids == identities[1:]
  write_rows(dev_archive, [])
  with pytest.raises(ValueError, match="entire input manifest"):
    load_verified_corpus(recipe)


def test_cluster_bootstrap_paired_identity():
  from src.diagnostics.context_reporting import POSTERIORS

  condition = {
    "scores": {
      "target_frames": {
        "reference_phones": 2,
        "deletion": 1,
        "substitution": 0,
        "insertion": 0,
        "empty": False,
        "raw_empty": False,
        "postprocessing_empty": False,
      }
    },
    **dict.fromkeys(POSTERIORS, 0.8),
  }
  result = paired_intervals(
    [
      ("r1", condition, condition),
      ("r1", condition, condition),
      ("r2", condition, condition),
    ],
    "target_frames",
    repetitions=20,
    seed=0,
  )
  assert result["recording_clusters"] == 2 and result["spans"] == 3
  assert result["metrics"]["deletion_percent"]["ci95"] == [0, 0]
