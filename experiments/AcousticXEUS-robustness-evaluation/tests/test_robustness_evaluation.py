import csv
import io
import json

import numpy as np
import pytest
import soundfile as sf

from src.artifacts import atomic_write_json, sha256_json
from src.config import file_sha256
from src.evaluation.metrics import token_metrics
from src.robustness.evaluate import (
  _prediction_identity,
  _restrict_unknown,
  _summary_csv,
  _write_jsonl,
  analyze,
  difference_in_degradation,
  model_preflight,
  prediction_shard_complete,
  representation_cache_identity,
  run_stage,
  score,
  select_cohort,
  transform_known_boundaries,
  validate_clean_equivalence,
  validate_identity,
)
from src.robustness.perturbations import perturb


def _cohort_rows(count=12):
  return [
    {
      "utt_id": f"u-{index}",
      "recording_id": f"r-{index // 2}",
      "recording_cluster": f"c-{index // 2}",
      "language": f"l-{index % 3}",
      "cohort": "known_span" if index % 2 else "full_utterance",
    }
    for index in range(count)
  ]


def _score(utt_id, cluster, hypothesis, *, condition="clean"):
  return {
    "utt_id": utt_id,
    "recording_id": cluster,
    "recording_cluster": cluster,
    "reference_tokens": ["a", "t"],
    "audio_sha256": "audio",
    "waveform_sha256": "waveform",
    "context_fingerprint": "context",
    "condition": condition,
    **token_metrics(["a", "t"], hypothesis, features=True),
  }


def _synthetic_completed_reporting_run(tmp_path):
  source = tmp_path / "source"
  source.mkdir()
  atomic_write_json(source / "prepare.json", {"records": []})
  output = tmp_path / "completed"
  output.mkdir()
  config = {
    "run": {"mode": "smoke", "seed": 13},
    "cohort": {"source": str(source)},
    "models": [
      {"name": "model", "source": "original"},
      {"name": "control", "source": "original"},
    ],
    "perturbations": [
      {"name": "clean", "strength": 0, "category": "nuisance"},
      {"name": "noise", "strength": 10, "category": "nuisance"},
    ],
    "comparisons": [
      {
        "family": "synthetic",
        "model": "model",
        "control": "control",
        "metrics": ["per", "pfer"],
      }
    ],
    "bootstrap": {"repetitions": 10, "seed": 5},
  }
  configuration = sha256_json(config)
  original_implementation = "historical-implementation"
  cohort_fingerprint = "synthetic-cohort"
  cohort = [
    {
      "utt_id": "u1",
      "recording_id": "r1",
      "recording_cluster": "c1",
      "reference_tokens": ["a", "t"],
      "audio_sha256": "audio-u1",
      "waveform_sha256": "source-u1",
      "context_fingerprint": "context-u1",
      "cohort_fingerprint": cohort_fingerprint,
    },
    {
      "utt_id": "u2",
      "recording_id": "r2",
      "recording_cluster": "c2",
      "reference_tokens": ["a", "🦜"],
      "audio_sha256": "audio-u2",
      "waveform_sha256": "source-u2",
      "context_fingerprint": "context-u2",
      "cohort_fingerprint": cohort_fingerprint,
    },
  ]
  _write_jsonl(output / "cohort.jsonl", cohort)
  atomic_write_json(
    output / "cohort_summary.json",
    {
      "cohort_fingerprint": cohort_fingerprint,
      "examples": 2,
      "independent_recording_clusters": 2,
      "languages": {"synthetic": 2},
      "label": "smoke",
    },
  )
  atomic_write_json(
    output / "run_identity.json",
    {
      "schema": "acousticxeus-standalone-robustness-v1",
      "configuration_fingerprint": configuration,
      "implementation_fingerprint": original_implementation,
    },
  )
  atomic_write_json(
    output / "preflight.json",
    {
      "status": "ready",
      "configuration_fingerprint": configuration,
      "implementation_fingerprint": original_implementation,
      "source_prepare": str(source / "prepare.json"),
      "source_prepare_sha256": file_sha256(source / "prepare.json"),
      "models": [{"name": "model"}, {"name": "control"}],
    },
  )
  perturbation_groups = {}
  condition_specs = {
    "clean": {
      "name": "clean",
      "strength": 0.0,
      "category": "nuisance",
      "id": "clean",
    },
    "noise_10": {
      "name": "noise",
      "strength": 10.0,
      "category": "nuisance",
      "id": "noise_10",
    },
  }
  for condition, spec in condition_specs.items():
    perturbation_configuration = sha256_json(
      {
        "condition": spec,
        "implementation": original_implementation,
        "sample_rate": 16000,
        "music_asset": None,
      }
    )
    perturbation_groups[condition] = [
      {
        "utt_id": row["utt_id"],
        "condition": condition,
        "implementation_fingerprint": original_implementation,
        "configuration_fingerprint": perturbation_configuration,
        "cohort_fingerprint": cohort_fingerprint,
        "source_waveform_sha256": row["waveform_sha256"],
        "transformed_waveform_sha256": f"{condition}-{row['utt_id']}",
      }
      for row in cohort
    ]
  _write_jsonl(
    output / "clean_perturbations.jsonl", perturbation_groups["clean"]
  )
  _write_jsonl(
    output / "perturbations.jsonl",
    perturbation_groups["clean"] + perturbation_groups["noise_10"],
  )
  hypotheses = {
    ("model", "clean", "u1"): ["a", "t"],
    ("model", "clean", "u2"): ["a", "🦜"],
    ("model", "noise_10", "u1"): ["a"],
    ("model", "noise_10", "u2"): ["a"],
    ("control", "clean", "u1"): ["a", "t"],
    ("control", "clean", "u2"): ["a", "🦜"],
    ("control", "noise_10", "u1"): [],
    ("control", "noise_10", "u2"): [],
  }
  for model in ("model", "control"):
    for condition, perturbation_rows in perturbation_groups.items():
      condition_fingerprint = sha256_json(perturbation_rows)
      predictions = []
      for row in cohort:
        predictions.append(
          {
            "schema": "acousticxeus-standalone-robustness-v1",
            "configuration_fingerprint": configuration,
            "implementation_fingerprint": original_implementation,
            "cohort_fingerprint": cohort_fingerprint,
            "condition_fingerprint": condition_fingerprint,
            "model": model,
            "model_fingerprint": f"{model}-fingerprint",
            "decoder_mode": "greedy",
            "condition": condition,
            "utt_id": row["utt_id"],
            "recording_id": row["recording_id"],
            "recording_cluster": row["recording_cluster"],
            "reference_tokens": row["reference_tokens"],
            "hypothesis_tokens": hypotheses[(model, condition, row["utt_id"])],
            "audio_sha256": row["audio_sha256"],
            "waveform_sha256": row["waveform_sha256"],
            "transformed_waveform_sha256": f"{condition}-{row['utt_id']}",
            "context_fingerprint": row["context_fingerprint"],
            "language": "synthetic",
            "cohort": "full_utterance",
            "duration_sec": 1.0,
            "phone_duration_sec": 0.1,
          }
        )
      _write_jsonl(
        output / "predictions" / model / "greedy" / f"{condition}.jsonl",
        predictions,
      )
  score(config, output)
  analyze(config, output)
  historical = source / "evaluate.json"
  atomic_write_json(historical, {"historical": True})
  clean_shards = {}
  results = []
  for model in ("model", "control"):
    path = output / "predictions" / model / "greedy" / "clean.jsonl"
    clean_shards[str(path.relative_to(output))] = file_sha256(path)
    results.append(
      {
        "model": model,
        "decoder_mode": "greedy",
        "equivalent": True,
      }
    )
  atomic_write_json(
    output / "clean_equivalence.json",
    {
      "configuration_fingerprint": configuration,
      "implementation_fingerprint": original_implementation,
      "cohort_fingerprint": cohort_fingerprint,
      "clean_shards": clean_shards,
      "historical_artifacts": {str(historical): file_sha256(historical)},
      "results": results,
    },
  )
  return config, output


def test_deterministic_perturbation_generation():
  samples = np.linspace(-0.2, 0.2, 1600, dtype=np.float32)
  first = perturb(samples, 16000, "noise", 10, seed=91)
  second = perturb(samples, 16000, "noise", 10, seed=91)
  assert np.array_equal(first.samples, second.samples)
  assert first.parameters == second.parameters


def test_cohort_selection_is_matched_deterministic_and_not_first_n():
  rows = _cohort_rows()
  first = select_cohort(rows, 6, 17)
  second = select_cohort(list(reversed(rows)), 6, 17)
  assert [row["utt_id"] for row in first] == [row["utt_id"] for row in second]
  assert {row["cohort"] for row in first} == {"full_utterance", "known_span"}
  assert {row["utt_id"] for row in first} != {row["utt_id"] for row in rows[:6]}


def test_identity_validation_rejects_reference_or_audio_drift():
  left = {
    "utt_id": "u",
    "recording_id": "r",
    "recording_cluster": "c",
    "reference_tokens": ["a"],
    "audio_sha256": "a",
    "waveform_sha256": "w",
    "context_fingerprint": "x",
  }
  validate_identity(left, dict(left))
  with pytest.raises(ValueError, match="audio_sha256"):
    validate_identity(left, {**left, "audio_sha256": "changed"})


def test_recording_cluster_bootstrap_and_difference_in_degradation():
  model_clean = [_score("u1", "c1", ["a", "t"]), _score("u2", "c2", ["a", "t"])]
  model_changed = [
    _score("u1", "c1", ["a"], condition="noise"),
    _score("u2", "c2", ["a", "t"], condition="noise"),
  ]
  control_clean = [_score("u1", "c1", ["a", "t"]), _score("u2", "c2", ["a", "t"])]
  control_changed = [
    _score("u1", "c1", [], condition="noise"),
    _score("u2", "c2", ["a"], condition="noise"),
  ]
  result = difference_in_degradation(
    model_changed,
    model_clean,
    control_changed,
    control_clean,
    repetitions=50,
    seed=7,
  )
  assert result["difference_in_degradation_pp"] < 0
  assert result["absolute_perturbed_difference_pp"] < 0
  assert result["independent_recording_clusters"] == 2
  assert result["bootstrap_repetitions"] == 50


def test_mutual_feature_coverage_uses_four_way_intersection():
  groups = [
    [_score("u1", "c1", ["a"]), _score("u2", "c2", ["a", "t"])],
    [_score("u1", "c1", ["a", "t"]), _score("u2", "c2", ["a", "t"])],
    [_score("u1", "c1", ["a"]), _score("u2", "c2", ["a", "t"])],
    [_score("u1", "c1", ["a", "t"]), _score("u2", "c2", ["a", "t"])],
  ]
  groups[0][1]["fed"] = None
  result = difference_in_degradation(*groups, metric="pfer", repetitions=10)
  assert result["mutually_supported_examples"] == 1


def test_summary_csv_preserves_per_and_pfer_feature_coverage_fields():
  common = {
    "clean": 10.0,
    "perturbed": 20.0,
    "absolute_degradation_pp": 10.0,
    "relative_degradation": 1.0,
  }
  metrics = {
    "models": {
      "B1": {
        "greedy": {
          "clean": {},
          "noise_10": {
            "robustness": {
              "per": common,
              "pfer": {
                **common,
                "mutually_feature_supported_examples": 7,
              },
            }
          },
        }
      }
    }
  }
  rows = list(csv.DictReader(io.StringIO(_summary_csv(metrics, {"comparisons": []}))))
  assert [row["metric"] for row in rows] == ["per", "pfer"]
  assert rows[0]["mutually_feature_supported_examples"] == ""
  assert rows[1]["mutually_feature_supported_examples"] == "7"


def test_summary_csv_rejects_undeclared_metric_fields():
  metrics = {
    "models": {
      "B1": {
        "greedy": {
          "clean": {},
          "noise_10": {
            "robustness": {
              "per": {
                "clean": 0,
                "perturbed": 1,
                "absolute_degradation_pp": 1,
                "relative_degradation": None,
                "unreviewed_metric_field": 2,
              }
            }
          },
        }
      }
    }
  }
  with pytest.raises(ValueError, match="unknown=.*unreviewed_metric_field"):
    _summary_csv(metrics, {"comparisons": []})


def test_reporting_only_recovery_generates_all_outputs_without_mutating_history(
  tmp_path, monkeypatch
):
  from src.robustness import evaluate

  config, output = _synthetic_completed_reporting_run(tmp_path)
  historical_paths = [
    output / "run_identity.json",
    output / "preflight.json",
    output / "cohort.jsonl",
    output / "cohort_summary.json",
    output / "clean_equivalence.json",
    output / "clean_perturbations.jsonl",
    output / "perturbations.jsonl",
    output / "metrics.json",
    output / "paired_comparisons.json",
    *sorted((output / "predictions").glob("*/*/*.jsonl")),
    *sorted((output / "local" / "scored").glob("*/*/*.jsonl")),
  ]
  before = {path: file_sha256(path) for path in historical_paths}

  def forbidden(*_args, **_kwargs):
    raise AssertionError("report recovery must not execute inference or perturbations")

  monkeypatch.setattr(evaluate, "run_inference", forbidden)
  monkeypatch.setattr(evaluate, "prepare_perturbations", forbidden)
  readiness = run_stage("recover-report", config, None, output)

  assert {path: file_sha256(path) for path in historical_paths} == before
  csv_path = output / "robustness_summary.csv"
  rows = list(csv.DictReader(io.StringIO(csv_path.read_text())))
  pfer = next(
    row
    for row in rows
    if row["model"] == "model"
    and row["condition"] == "noise_10"
    and row["metric"] == "pfer"
  )
  assert pfer["mutually_feature_supported_examples"] == "1"
  assert (output / "figures" / "per_degradation.png").is_file()
  assert (output / "figures" / "pfer_degradation.png").is_file()
  assert (output / "figures" / "paired_robustness_effects.png").is_file()
  assert "standalone robustness evaluation" in (
    output / "robustness_report.md"
  ).read_text()
  assert json.loads((output / "readiness.json").read_text()) == readiness
  recovery = readiness["reporting_recovery"]
  assert recovery["original_implementation_fingerprint"] == (
    "historical-implementation"
  )
  assert recovery["historical_fingerprints_rewritten"] is False
  assert recovery["inference_rerun"] is False
  assert recovery["perturbations_regenerated"] is False
  assert recovery["models_retrained"] is False


def test_known_span_timing_and_unknown_prediction_exclusion():
  assert transform_known_boundaries([(0.2, 0.6)], 1.0, 2.0) == [(0.4, 1.2)]
  report = {
    "phones": ["a", "x"],
    "emissions": [
      {"token": "a", "start_sec": 0.45, "end_sec": 0.55},
      {"token": "x", "start_sec": 1.5, "end_sec": 1.6},
    ],
  }
  phones, excluded = _restrict_unknown(
    report,
    {"utt_id": "u", "cohort": "known_span"},
    {"timing_transformation": {"known_intervals_sec": [(0.4, 1.2)]}},
  )
  assert phones == ["a"]
  assert excluded == 1


def test_reference_policy_marks_phonetic_sensitivity():
  result = perturb(np.ones(1000, dtype=np.float32) * 0.01, 16000, "formant", 1.1)
  assert result.reference_policy == "phonetic_sensitivity"
  assert result.may_cross_phonetic_boundary


def test_negative_control_must_be_actual_shuffled_bundle(tmp_path, monkeypatch):
  bundle = tmp_path / "bundle.pt"
  bundle.write_bytes(b"probe")
  monkeypatch.setattr(
    "src.robustness.evaluate._bundle_probe",
    lambda _path: {"kind": "phase3c", "experiment": "C7"},
  )
  with pytest.raises(ValueError, match="actual shuffled-acoustic"):
    model_preflight({"name": "C-shuffled", "source": str(bundle)})


def test_clean_prediction_equivalence_passes_and_fails_closed(tmp_path):
  output = tmp_path / "run"
  observed = {
    "model": "B1",
    "decoder_mode": "greedy",
    "condition": "clean",
    "utt_id": "u1",
    "reference_tokens": ["a"],
    "hypothesis_tokens": ["a"],
    "recording_cluster": "c1",
    "cohort": "full_utterance",
  }
  historical = tmp_path / "historical.jsonl"
  _write_jsonl(historical, [observed])
  config = {
    "models": [
      {
        "name": "B1",
        "decoder_modes": ["greedy"],
        "equivalence_predictions": str(historical),
      }
    ]
  }
  cohort = [{"utt_id": "u1", "cohort_fingerprint": "cohort"}]
  _write_jsonl(output / "cohort.jsonl", cohort)
  _write_jsonl(
    output / "predictions" / "B1" / "greedy" / "clean.jsonl",
    [{**observed, **_prediction_identity(config, cohort)}],
  )
  assert validate_clean_equivalence(config, output)["results"][0]["equivalent"]
  _write_jsonl(historical, [{**observed, "decoder": {"temperature": 0.9}}])
  with pytest.raises(RuntimeError, match="equivalence failed"):
    validate_clean_equivalence(config, output)
  equivalence = json.loads((output / "clean_equivalence.json").read_text())
  discrepancies = equivalence["results"][0]["discrepancies"]
  assert discrepancies[0]["reason"] == "frozen_decoder_mismatch"
  _write_jsonl(historical, [{**observed, "hypothesis_tokens": []}])
  with pytest.raises(RuntimeError, match="equivalence failed"):
    validate_clean_equivalence(config, output)


def test_resume_accepts_only_complete_matching_prediction_shards(tmp_path):
  shard = tmp_path / "predictions.jsonl"
  identity = {
    "configuration_fingerprint": "config",
    "implementation_fingerprint": "code",
  }
  _write_jsonl(
    shard,
    [
      {"utt_id": "u1", **identity},
      {"utt_id": "u2", **identity},
    ],
  )
  assert prediction_shard_complete(shard, {"u1", "u2"}, identity)
  assert not prediction_shard_complete(shard, {"u1", "u2", "u3"}, identity)
  assert not prediction_shard_complete(
    shard,
    {"u1", "u2"},
    {
      **identity,
      "implementation_fingerprint": "changed",
    },
  )
  _write_jsonl(shard, [{"utt_id": "u1", "configuration_fingerprint": "config"}])
  assert not prediction_shard_complete(shard, {"u1"}, identity)


def test_clean_stage_runs_without_perturbations_and_is_reused(tmp_path, monkeypatch):
  from src.robustness import evaluate

  old_output = tmp_path / "old"
  atomic_write_json(old_output / "preflight.json", {"old": True})
  run = tmp_path / "historical"
  run.mkdir()
  audio = run / "sample.wav"
  sf.write(audio, np.ones(3200, dtype=np.float32) * 0.1, 16000)
  sample = {
    "utt_id": "u",
    "audio_path": str(audio),
    "audio_sha256": file_sha256(audio),
    "source_sample_rate": 16000,
    "partition": "development",
    "language": "x",
    "recording_cluster": "r",
    "cohort": "full_utterance",
    "duration_sec": 0.2,
    "reference": ["a"],
  }
  atomic_write_json(run / "prepare.json", {"records": [sample]})
  atomic_write_json(
    run / "evaluate.json",
    {
      "partition": "development",
      "primary_greedy_results": {
        "B0": {"rows": [{"utt_id": "u", "hypothesis_tokens": ["a"]}]},
      },
    },
  )
  config = {
    "run": {"mode": "smoke"},
    "cohort": {"source": str(run)},
    "models": [
      {
        "name": "B0",
        "source": "original",
        "equivalence_predictions": str(run / "evaluate.json"),
      }
    ],
    "perturbations": [{"name": "noise", "strength": 10}],
  }
  calls = []

  class Runner:
    def __init__(self, *_args, **_options):
      self.model = None
      self.recognizer = object()
      self.context = {"kind": "original"}
      self.fingerprint = "model"

    def window(self, _samples, _original, _diagnostics, *, evaluation_record):
      assert evaluation_record == sample
      calls.append(True)
      return {"phones": ["a"]}

  monkeypatch.setattr(evaluate, "Runner", Runner)
  with pytest.raises(ValueError, match="Existing output"):
    run_stage("cohort", config, None, old_output)
  assert json.loads((old_output / "preflight.json").read_text()) == {"old": True}
  with pytest.raises(ValueError, match="historical"):
    run_stage("cohort", config, None, run / "nested")
  output = tmp_path / "new"
  run_stage("cohort", config, None, output)
  with pytest.raises(ValueError, match="before robustness"):
    run_stage("perturb", config, None, output)
  run_stage("clean-inference", config, None, output)
  assert not (output / "perturbations.jsonl").exists()
  assert len(list((output / "local" / "waveforms").rglob("*.npz"))) == 1
  run_stage("equivalence", config, None, output)
  run_stage("perturb", config, None, output)
  run_stage("inference", config, None, output)
  assert len(calls) == 2  # one clean and one noisy forward
  run_stage("inference", config, None, output)
  assert len(calls) == 2
  atomic_write_json(run / "evaluate.json", {})
  with pytest.raises(ValueError, match="stale or failed"):
    run_stage("inference", config, None, output)


def test_representation_cache_identity_covers_all_compatibility_fields():
  base = dict(
    waveform_sha256="w",
    checkpoint_sha256="c",
    precision="float32",
    preprocessing={"sample_rate": 16000},
    representations=["12", "final"],
  )
  identity = representation_cache_identity(**base)
  assert identity == representation_cache_identity(**base)
  assert identity != representation_cache_identity(**{**base, "precision": "float16"})
  assert identity != representation_cache_identity(
    **{**base, "waveform_sha256": "other"}
  )


def test_missing_run_checkpoint_fails_preflight(tmp_path):
  run = tmp_path / "run"
  run.mkdir()
  (run / "select.json").write_text(json.dumps({"experiments": {}}))
  (run / "calibrate.json").write_text("{}")
  with pytest.raises(FileNotFoundError, match="incomplete run directory"):
    model_preflight({"name": "B1", "source": str(run), "experiment": "B1"})


def test_protected_data_rejection(tmp_path):
  source = tmp_path / "prepare.json"
  source.write_text(json.dumps({"records": [{"partition": "protected"}]}))
  from src.robustness.evaluate import _read_source_records

  with pytest.raises(ValueError, match="Protected"):
    _read_source_records({"cohort": {"source": str(source), "partition": "protected"}})
