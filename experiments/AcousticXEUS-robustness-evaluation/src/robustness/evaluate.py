"""Standalone, resumable robustness evaluation over completed AcousticXEUS runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter, time
from typing import Any

import numpy as np

from src.artifacts import (
  atomic_savez,
  atomic_write_json,
  atomic_write_text,
  sha256_json,
)
from src.audio import load_audio
from src.config import file_sha256, load_toml
from src.evaluation.articulatory_errors import feature_error_analysis
from src.evaluation.metrics import aggregate, token_metrics
from src.inference.deployment import (
  BUNDLE_SCHEMA,
  Runner,
  SharedObservationCache,
  pack_phase3b,
)
from src.phase3.extraction import _audio
from src.phase3b.eligibility import evaluation_sample
from src.robustness.perturbations import perturb

SCHEMA = "acousticxeus-standalone-robustness-v1"
IMPLEMENTATION_FILES = (
  Path(__file__),
  Path(__file__).with_name("perturbations.py"),
  Path(__file__).parents[1] / "evaluation" / "metrics.py",
  Path(__file__).parents[1] / "evaluation" / "paired.py",
  Path(__file__).parents[1] / "evaluation" / "articulatory_errors.py",
  Path(__file__).parents[1] / "inference" / "deployment.py",
  *(
    Path(__file__).parents[1] / filename
    for filename in (
      "models/phoneticxeus.py",
      "phase3/calibration.py",
      "phase3/decoding.py",
      "phase3/extraction.py",
      "phase3/representation_fusion.py",
      "phase3/types.py",
      "phase3b/model.py",
      "phase3b/references.py",
      "phase3c/inference.py",
      "phase3c/model.py",
      "phase3c/acoustic.py",
      "phase3c/alignment.py",
      "phase3c/normalization.py",
      "diagnostics/context_audio.py",
      "diagnostics/ctc_context.py",
    )
  ),
)
DEFAULT_CONDITIONS = (
  ("clean", 0.0, "nuisance"),
  ("pitch", -2.0, "nuisance"),
  ("pitch", 2.0, "nuisance"),
  ("formant", 0.9, "phonetic_sensitivity"),
  ("formant", 1.1, "phonetic_sensitivity"),
  ("noise", 10.0, "nuisance"),
  ("reverberation", 0.4, "nuisance"),
  ("speaking_rate", 0.9, "phonetic_sensitivity"),
  ("speaking_rate", 1.1, "phonetic_sensitivity"),
  ("gain", -6.0, "nuisance"),
  ("lowpass", 4000.0, "nuisance"),
)
MODE_LIMITS = {"smoke": 8, "pilot": 50, "intermediate": 500, "full": None}
ROBUSTNESS_METRIC_FIELDS = (
  "clean",
  "perturbed",
  "absolute_degradation_pp",
  "relative_degradation",
  "mutually_feature_supported_examples",
)
SUMMARY_CSV_FIELDS = (
  "model",
  "decoder_mode",
  "condition",
  "metric",
  *ROBUSTNESS_METRIC_FIELDS,
  "robustness_vs_control_pp",
  "ci95_low",
  "ci95_high",
  "clusters",
)


def _json(path: str | Path) -> Any:
  return json.loads(Path(path).read_text(encoding="utf-8"))


def _jsonl(path: str | Path) -> list[dict[str, Any]]:
  rows = []
  for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
    if not line.strip():
      continue
    value = json.loads(line)
    if not isinstance(value, dict):
      raise ValueError(f"{path}:{number}: expected one JSON object per line")
    rows.append(value)
  return rows


def _write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
  atomic_write_text(
    path,
    "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
  )


def _safe(value: str) -> str:
  return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "item"


def _array_sha256(samples: np.ndarray) -> str:
  return hashlib.sha256(
    np.ascontiguousarray(samples, dtype=np.float32).view(np.uint8)
  ).hexdigest()


def condition_id(name: str, strength: float) -> str:
  if name == "clean":
    return "clean"
  value = format(float(strength), ".12g").replace("-", "minus_").replace(".", "p")
  return f"{name}_{value}"


def implementation_fingerprint() -> str:
  return sha256_json(
    [
      (str(path.relative_to(Path(__file__).parents[2])), file_sha256(path))
      for path in IMPLEMENTATION_FILES
    ]
  )


def load_configuration(path: str | Path) -> dict[str, Any]:
  config = load_toml(path)
  required = {"run", "cohort", "models"}
  missing = sorted(required - config.keys())
  if missing:
    raise ValueError(f"Robustness config is missing sections: {', '.join(missing)}")
  if not isinstance(config["models"], list) or not config["models"]:
    raise ValueError("Robustness config requires at least one [[models]] table")
  names = [str(model.get("name", "")) for model in config["models"]]
  if any(not name for name in names) or len(set(names)) != len(names):
    raise ValueError("Model names must be nonempty and unique")
  mode = config["run"].get("mode", "pilot")
  if mode not in MODE_LIMITS:
    raise ValueError(f"Unknown evaluation mode {mode!r}")
  return config


def conditions(config: dict[str, Any]) -> list[dict[str, Any]]:
  configured = config.get("perturbations")
  values = (
    [
      {"name": name, "strength": strength, "category": category}
      for name, strength, category in DEFAULT_CONDITIONS
    ]
    if not configured
    else [dict(row) for row in configured]
  )
  if not any(row.get("name") == "clean" for row in values):
    values.insert(0, {"name": "clean", "strength": 0.0, "category": "nuisance"})
  result = []
  seen = set()
  for row in values:
    name = str(row["name"])
    strength = float(row.get("strength", 0.0))
    identifier = condition_id(name, strength)
    if identifier in seen:
      raise ValueError(f"Duplicate perturbation condition {identifier}")
    seen.add(identifier)
    result.append(
      {
        **row,
        "name": name,
        "strength": strength,
        "id": identifier,
        "category": row.get(
          "category",
          "phonetic_sensitivity"
          if name in {"formant", "speaking_rate", "duration"}
          else "nuisance",
        ),
      }
    )
  return result


def _source_prepare(config: dict[str, Any]) -> Path:
  source = Path(config["cohort"]["source"]).expanduser().resolve()
  return source / "prepare.json" if source.is_dir() else source


def _read_source_records(config: dict[str, Any]) -> tuple[list[dict[str, Any]], Path]:
  source = _source_prepare(config)
  value = _json(source)
  records = value.get("records") if isinstance(value, dict) else value
  if not isinstance(records, list) or not records:
    raise ValueError(f"Cohort source has no records: {source}")
  partition = config["cohort"].get("partition", "development")
  selected = [dict(row) for row in records if row.get("partition") == partition]
  if partition == "protected" or any(
    row.get("partition") == "protected" for row in selected
  ):
    raise ValueError("Protected final-evaluation data are rejected by this runner")
  if partition != "development":
    raise ValueError("Standalone robustness cohorts must use partition='development'")
  if not selected:
    raise ValueError(f"No {partition!r} records in {source}")
  return selected, source


def select_cohort(
  records: list[dict[str, Any]], limit: int | None, seed: int
) -> list[dict[str, Any]]:
  """Select both supervision cohorts with recording/language stratification."""
  if any(not row.get("recording_cluster") for row in records):
    raise ValueError("Every robustness row requires a recording_cluster")
  if len({str(row.get("utt_id")) for row in records}) != len(records):
    raise ValueError("Cohort contains missing or duplicate utt_id values")
  return sorted(
    evaluation_sample(records, limit, seed),
    key=lambda row: (str(row["recording_cluster"]), str(row["utt_id"])),
  )


def _known_intervals(row: dict[str, Any]) -> list[tuple[float, float]]:
  intervals = [
    (float(item["start_sec"]), float(item["end_sec"]))
    for item in row.get("intervals", [])
    if item.get("kind") == "known"
  ]
  return [(start, end) for start, end in intervals if 0 <= start < end]


def transform_known_boundaries(
  intervals: list[tuple[float, float]], original_duration: float, new_duration: float
) -> list[tuple[float, float]]:
  if original_duration <= 0 or new_duration <= 0:
    raise ValueError("Known-span timing transformation requires positive durations")
  scale = new_duration / original_duration
  return [(start * scale, end * scale) for start, end in intervals]


def validate_identity(left: dict[str, Any], right: dict[str, Any]) -> None:
  for field in (
    "utt_id",
    "recording_id",
    "recording_cluster",
    "reference_tokens",
    "audio_sha256",
    "waveform_sha256",
    "context_fingerprint",
  ):
    if left.get(field) != right.get(field):
      raise ValueError(f"{left.get('utt_id')}: paired identity mismatch in {field}")


def representation_cache_identity(
  *,
  waveform_sha256: str,
  checkpoint_sha256: str,
  precision: str,
  preprocessing: dict[str, Any],
  representations: list[str],
) -> str:
  """Fingerprint every contract that permits representation reuse."""
  return sha256_json(
    {
      "waveform_sha256": waveform_sha256,
      "checkpoint_sha256": checkpoint_sha256,
      "precision": precision,
      "preprocessing": preprocessing,
      "representations": sorted(representations),
    }
  )


def prepare_cohort(config: dict[str, Any], output: Path) -> dict[str, Any]:
  records, source = _read_source_records(config)
  mode = config["run"].get("mode", "pilot")
  seed = int(config["run"].get("seed", 0))
  limit = config["cohort"].get("limit", MODE_LIMITS[mode])
  selected = select_cohort(records, None if limit is None else int(limit), seed)
  rows = []
  for source_row in selected:
    reference = source_row.get("reference")
    if not isinstance(reference, list) or not reference:
      raise ValueError(f"{source_row.get('utt_id')}: missing reference phone tokens")
    if source_row.get("cohort") not in {"full_utterance", "known_span"}:
      raise ValueError(f"{source_row.get('utt_id')}: unknown supervision cohort")
    if source_row.get("cohort") == "known_span" and not source_row.get("native_crop"):
      raise ValueError(f"{source_row.get('utt_id')}: known span lacks native_crop")
    if (
      source_row.get("audio_sha256")
      and Path(str(source_row.get("audio_path", ""))).is_file()
      and file_sha256(source_row["audio_path"]) != source_row["audio_sha256"]
    ):
      raise ValueError(f"{source_row['utt_id']}: source audio checksum changed")
    samples = _audio(source_row)
    duration = len(samples) / 16000
    expected = float(source_row["duration_sec"])
    if abs(duration - expected) > 1 / 16000 + 1e-8:
      raise ValueError(
        f"{source_row['utt_id']}: verified duration differs from loaded audio"
      )
    known = _known_intervals(source_row)
    if source_row["cohort"] == "known_span" and not known:
      raise ValueError(f"{source_row['utt_id']}: known span has no known intervals")
    audio_identity = source_row.get("audio_sha256") or source_row.get(
      "source_recording_sha256"
    )
    context = {
      "native_crop": source_row.get("native_crop"),
      "cohort": source_row["cohort"],
      "known_intervals": known,
      "phone_duration_sec": (
        sum(end - start for start, end in known) / len(known) if known else None
      ),
      "duration_sec": duration,
      "sample_rate": 16000,
    }
    rows.append(
      {
        "schema": SCHEMA,
        "utt_id": str(source_row["utt_id"]),
        "parent_utt_id": source_row.get("parent_utt_id"),
        "recording_id": str(source_row.get("recording_id") or source_row["utt_id"]),
        "recording_cluster": str(source_row["recording_cluster"]),
        "speaker_id": source_row.get("speaker_id"),
        "language": str(source_row.get("language", "unknown")),
        "cohort": source_row["cohort"],
        "partition": source_row["partition"],
        "duration_sec": duration,
        "reference_tokens": list(reference),
        "known_intervals": known,
        "phone_duration_sec": context["phone_duration_sec"],
        "audio_path": source_row.get("audio_path"),
        "audio_sha256": audio_identity,
        "waveform_sha256": _array_sha256(samples),
        "context_fingerprint": sha256_json(context),
        "source_record": source_row,
      }
    )
  cohort_fingerprint = sha256_json(
    [
      {
        key: row[key]
        for key in (
          "utt_id",
          "recording_cluster",
          "reference_tokens",
          "audio_sha256",
          "waveform_sha256",
          "context_fingerprint",
        )
      }
      for row in rows
    ]
  )
  for row in rows:
    row["cohort_fingerprint"] = cohort_fingerprint
  _write_jsonl(output / "cohort.jsonl", rows)
  report = {
    "schema": SCHEMA,
    "source": str(source),
    "source_sha256": file_sha256(source),
    "cohort_fingerprint": cohort_fingerprint,
    "selection": "recording-and-language-stratified with supervision-cohort balance",
    "mode": mode,
    "examples": len(rows),
    "recordings": len({row["recording_id"] for row in rows}),
    "independent_recording_clusters": len({row["recording_cluster"] for row in rows}),
    "languages": dict(sorted(Counter(row["language"] for row in rows).items())),
    "cohorts": dict(sorted(Counter(row["cohort"] for row in rows).items())),
    "protected_data": False,
    "label": "full-development" if mode == "full" else mode,
    "not_final_protected_testing": True,
  }
  atomic_write_json(output / "cohort_summary.json", report)
  return report


def _bundle_probe(path: Path) -> dict[str, Any]:
  import torch

  bundle = torch.load(path, map_location="cpu", weights_only=True)
  context = bundle.get("context", {})
  if context.get("schema") not in {None, BUNDLE_SCHEMA}:
    raise ValueError(f"{path}: unsupported deployment bundle schema")
  if context.get("synthetic"):
    raise ValueError(f"{path}: synthetic bundles cannot evaluate real data")
  if context.get("kind", "phase3c") not in {"phase3a", "phase3b", "phase3c"}:
    raise ValueError(f"{path}: unsupported bundle kind")
  return context


def _run_requirements(model: dict[str, Any], source: Path) -> list[Path]:
  common = [source / "select.json", source / "calibrate.json"]
  if (source / "deployment.json").is_file():
    return [*common, source / "deployment.json"]
  workflow = Path(model.get("workflow_config", "configs/phase3b/workflow.toml"))
  return [*common, source / "estimate.json", workflow]


def model_preflight(model: dict[str, Any]) -> dict[str, Any]:
  source_value = str(model.get("source", ""))
  if source_value == "original":
    return {
      "name": model["name"],
      "source": "original",
      "available": True,
      "kind": "original",
      "decoder_modes": model.get("decoder_modes", ["greedy"]),
    }
  source = Path(source_value).expanduser().resolve()
  if not source.exists():
    raise FileNotFoundError(f"{model['name']}: missing model input {source}")
  if source.is_file():
    context = _bundle_probe(source)
    experiment = context.get("experiment")
    if model.get("experiment") and experiment != model["experiment"]:
      raise ValueError(f"{model['name']}: bundle experiment is {experiment!r}")
    if model["name"] == "C-shuffled" and experiment != "C-shuffled":
      raise ValueError("C-shuffled must use its actual shuffled-acoustic bundle")
    return {
      "name": model["name"],
      "source": str(source),
      "source_sha256": file_sha256(source),
      "available": True,
      "kind": context.get("kind", "phase3c"),
      "experiment": experiment,
      "checkpoint_sha256": context.get("checkpoint_sha256"),
      "decoder_modes": model.get("decoder_modes", ["greedy", "calibrated"]),
      "frozen_calibration": context.get("decoder"),
    }
  missing = [
    str(path) for path in _run_requirements(model, source) if not path.is_file()
  ]
  if missing:
    raise FileNotFoundError(
      f"{model['name']}: incomplete run directory; missing={missing}"
    )
  selected = (
    _json(source / "select.json").get("experiments", {}).get(model.get("experiment"))
  )
  if not selected or selected.get("status") != "trained":
    raise ValueError(f"{model['name']}: requested experiment is not trained")
  checkpoint = Path(selected["checkpoint"])
  if not checkpoint.is_file():
    raise FileNotFoundError(f"{model['name']}: missing checkpoint {checkpoint}")
  calibration = (
    _json(source / "calibrate.json").get("experiments", {}).get(model.get("experiment"))
  )
  if not calibration or "selected" not in calibration:
    raise ValueError(f"{model['name']}: frozen decoder calibration is missing")
  return {
    "name": model["name"],
    "source": str(source),
    "available": True,
    "kind": "phase3c" if (source / "deployment.json").is_file() else "phase3b",
    "experiment": model.get("experiment"),
    "checkpoint": str(checkpoint),
    "checkpoint_sha256": file_sha256(checkpoint),
    "decoder_modes": model.get("decoder_modes", ["greedy", "calibrated"]),
    "frozen_calibration": calibration["selected"],
  }


def preflight(
  config: dict[str, Any], config_path: Path, output: Path
) -> dict[str, Any]:
  import torch

  device = config["run"].get("device", "cpu")
  if str(device).startswith("cuda") and not torch.cuda.is_available():
    raise RuntimeError("CUDA was requested but is unavailable")
  records, source = _read_source_records(config)
  models = [model_preflight(model) for model in config["models"]]
  music = config.get("music", {})
  if any(row["name"] == "background_music" for row in conditions(config)):
    asset = Path(str(music.get("path", ""))).expanduser()
    if not asset.is_file():
      raise FileNotFoundError("background_music requires a local [music].path")
  report = {
    "schema": SCHEMA,
    "status": "ready",
    "created_unix": time(),
    "python": sys.version,
    "platform": platform.platform(),
    "torch": torch.__version__,
    "device": device,
    "cuda_available": torch.cuda.is_available(),
    "config": str(config_path),
    "config_sha256": file_sha256(config_path),
    "configuration_fingerprint": sha256_json(config),
    "implementation_fingerprint": implementation_fingerprint(),
    "source_prepare": str(source),
    "source_prepare_sha256": file_sha256(source),
    "development_candidates": len(records),
    "models": models,
    "conditions": conditions(config),
    "provenance": {
      "base": (
        "origin/feature/inference-pipeline@30128d1bc1b83f47672b9b452ef53581c630af5e"
      ),
      "phonetic_evaluation_source": (
        "origin/feature/phonetic-evaluation@89bcfb72e4e1078b319fc1c8326679f8e9dd58ea"
      ),
      "excluded_results_commit": "96abcd82c35695b4d19f76a0acf62f05eff69a00",
    },
    "historical_workflows_modified": False,
  }
  atomic_write_json(output / "preflight.json", report)
  return report


def dry_run(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
  records, _ = _read_source_records(config)
  mode = config["run"].get("mode", "pilot")
  limit = config["cohort"].get("limit", MODE_LIMITS[mode])
  selected = select_cohort(
    records, None if limit is None else int(limit), int(config["run"].get("seed", 0))
  )
  condition_count = len(conditions(config))
  model_count = len(config["models"])
  duration = sum(float(row["duration_sec"]) for row in selected)
  sample_bytes = round(duration * 16000 * 4 * condition_count)
  prediction_bytes = len(selected) * condition_count * model_count * 4096
  return {
    "schema": SCHEMA,
    "config": str(config_path),
    "mode": mode,
    "models": [model_preflight(model) for model in config["models"]],
    "cohort_examples": len(selected),
    "recording_clusters": len({row["recording_cluster"] for row in selected}),
    "languages": dict(sorted(Counter(row["language"] for row in selected).items())),
    "conditions": condition_count,
    "waveform_condition_pairs": len(selected) * condition_count,
    "estimated_backbone_forward_calls": len(selected) * condition_count,
    "model_condition_predictions": len(selected) * condition_count * model_count,
    "estimated_waveform_cache_bytes": sample_bytes,
    "estimated_prediction_bytes": prediction_bytes,
    "estimated_storage_bytes": sample_bytes + prediction_bytes,
    "memory_note": (
      "Waveforms are loaded one at a time; shared observations use a bounded LRU."
    ),
  }


def _music(config: dict[str, Any]) -> tuple[np.ndarray | None, dict[str, Any] | None]:
  if not any(row["name"] == "background_music" for row in conditions(config)):
    return None, None
  settings = config.get("music", {})
  path = Path(settings["path"]).expanduser().resolve()
  audio = load_audio(path, 16000)
  return audio.samples, {
    "path": str(path),
    "sha256": file_sha256(path),
    "license": settings.get("license"),
    "license_source": settings.get("license_source"),
  }


def _measured_snr(signal: np.ndarray, mixture: np.ndarray) -> float | None:
  noise = mixture.astype(np.float64) - signal.astype(np.float64)
  signal_rms = float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))
  noise_rms = float(np.sqrt(np.mean(noise**2)))
  return (
    20 * math.log10(signal_rms / noise_rms)
    if signal_rms > 0 and noise_rms > 0
    else None
  )


def prepare_perturbations(
  config: dict[str, Any], output: Path, *, clean_only: bool = False
) -> dict[str, Any]:
  cohort = _jsonl(output / "cohort.jsonl")
  seed = int(config["run"].get("seed", 0))
  background, asset = (None, None) if clean_only else _music(config)
  specs = [
    spec for spec in conditions(config) if not clean_only or spec["id"] == "clean"
  ]
  implementation = implementation_fingerprint()
  rows = []
  cache_root = output / "local" / "waveforms"
  for item in cohort:
    source = _audio(item["source_record"])
    if _array_sha256(source) != item["waveform_sha256"]:
      raise ValueError(f"{item['utt_id']}: cohort waveform identity changed")
    for spec in specs:
      local_seed = int(
        sha256_json([seed, item["recording_id"], spec["id"]])[:16], 16
      ) % (2**32)
      if spec["name"] == "clean":
        transformed = source
        policy = "reference_preserving"
        method = "identity"
        may_change = False
        parameters = {"sample_rate": 16000}
      else:
        result = perturb(
          source,
          16000,
          spec["name"],
          spec["strength"],
          seed=local_seed,
          background=background,
        )
        transformed = result.samples
        policy = result.reference_policy
        method = result.method
        may_change = result.may_cross_phonetic_boundary
        parameters = result.parameters
      relative = Path(_safe(item["utt_id"])) / f"{spec['id']}.npz"
      atomic_savez(
        cache_root / relative,
        samples=np.ascontiguousarray(transformed, dtype=np.float32),
      )
      original_duration = len(source) / 16000
      duration = len(transformed) / 16000
      timing = {
        "kind": "linear_scale" if len(transformed) != len(source) else "identity",
        "scale": duration / original_duration,
        "known_intervals_sec": transform_known_boundaries(
          item["known_intervals"], original_duration, duration
        ),
      }
      measured_snr = (
        _measured_snr(source, transformed)
        if spec["name"] in {"noise", "background_music"}
        and len(source) == len(transformed)
        else None
      )
      rows.append(
        {
          "schema": SCHEMA,
          "utt_id": item["utt_id"],
          "recording_id": item["recording_id"],
          "recording_cluster": item["recording_cluster"],
          "cohort_fingerprint": item["cohort_fingerprint"],
          "condition": spec["id"],
          "perturbation_type": spec["name"],
          "severity": spec["strength"],
          "category": spec["category"],
          "seed": local_seed,
          "implementation_fingerprint": implementation,
          "configuration_fingerprint": sha256_json(
            {
              "condition": spec,
              "implementation": implementation,
              "sample_rate": 16000,
              "music_asset": asset if spec["name"] == "background_music" else None,
            }
          ),
          "method": method,
          "parameters": parameters,
          "reference_validity_policy": policy,
          "may_alter_phonetic_identity": may_change,
          "original_duration_sec": original_duration,
          "transformed_duration_sec": duration,
          "timing_transformation": timing,
          "source_waveform_sha256": item["waveform_sha256"],
          "transformed_waveform_sha256": _array_sha256(transformed),
          "cache_path": str(relative),
          "music_asset": asset if spec["name"] == "background_music" else None,
          "measured_snr_db": measured_snr,
        }
      )
  name = "clean_perturbations.jsonl" if clean_only else "perturbations.jsonl"
  _write_jsonl(output / name, rows)
  return {
    "pairs": len(rows),
    "waveforms_created_once_per_recording_condition": True,
    "cache_root": str(cache_root),
  }


def _materialize_model(model: dict[str, Any], output: Path) -> str:
  source_value = str(model["source"])
  if source_value == "original":
    return source_value
  source = Path(source_value).expanduser().resolve()
  if source.is_file():
    return str(source)
  destination = output / "local" / "bundles" / f"{_safe(model['name'])}.pt"
  if destination.is_file():
    model_preflight({**model, "source": str(destination)})
    return str(destination)
  destination.parent.mkdir(parents=True, exist_ok=True)
  if (source / "deployment.json").is_file():
    import torch

    from src.phase3c.inference import pack

    pack(source, model["experiment"], destination)
    bundle = torch.load(destination, map_location="cpu", weights_only=True)
    bundle["context"].update(
      schema=BUNDLE_SCHEMA, kind="phase3c", experiment=model["experiment"]
    )
    descriptor, temporary = tempfile.mkstemp(
      prefix=".bundle.", suffix=".pt", dir=destination.parent
    )
    os.close(descriptor)
    try:
      torch.save(bundle, temporary)
      Path(temporary).replace(destination)
    except BaseException:
      Path(temporary).unlink(missing_ok=True)
      raise
  else:
    pack_phase3b(
      source,
      model["experiment"],
      destination,
      model.get("workflow_config", "configs/phase3b/workflow.toml"),
    )
  model_preflight({**model, "source": str(destination)})
  return str(destination)


def _restrict_unknown(
  report: dict[str, Any], cohort: dict[str, Any], perturbation_row: dict[str, Any]
) -> tuple[list[str], int]:
  if cohort["cohort"] != "known_span":
    return list(report["phones"]), 0
  known = perturbation_row["timing_transformation"]["known_intervals_sec"]
  if not known:
    raise ValueError(f"{cohort['utt_id']}: no temporal mapping for known-span scoring")
  kept = []
  excluded = 0
  for event in report.get("emissions", []):
    midpoint = (float(event["start_sec"]) + float(event["end_sec"])) / 2
    if any(start <= midpoint <= end for start, end in known):
      kept.append(event["token"])
    else:
      excluded += 1
  return kept, excluded


def _shard_path(output: Path, model: str, decoder: str, condition: str) -> Path:
  return (
    output / "predictions" / _safe(model) / _safe(decoder) / f"{_safe(condition)}.jsonl"
  )


def prediction_shard_complete(
  path: str | Path, expected_ids: set[str], identity: dict[str, Any]
) -> bool:
  source = Path(path)
  if not source.is_file():
    return False
  rows = _jsonl(source)
  return (
    len(rows) == len(expected_ids)
    and {row.get("utt_id") for row in rows} == expected_ids
    and all(
      all(row.get(key) == value for key, value in identity.items()) for row in rows
    )
  )


def _prediction_identity(config, cohort, *, implementation=None):
  return {
    "configuration_fingerprint": sha256_json(config),
    "implementation_fingerprint": implementation or implementation_fingerprint(),
    "cohort_fingerprint": cohort[0]["cohort_fingerprint"],
  }


def run_inference(
  config: dict[str, Any], output: Path, *, clean_only: bool = False
) -> dict[str, Any]:
  cohort = _jsonl(output / "cohort.jsonl")
  cohort_by_id = {row["utt_id"]: row for row in cohort}
  manifest = "clean_perturbations.jsonl" if clean_only else "perturbations.jsonl"
  perturbation_rows = _jsonl(output / manifest)
  expected_ids = set(cohort_by_id)
  identity = _prediction_identity(config, cohort)
  cache_root = output / "local" / "waveforms"
  device = str(config["run"].get("device", "cpu"))
  cache_dir = config["run"].get("cache_dir")
  maximum_entries = int(config["run"].get("observation_cache_entries", 2))
  profile = {"started_unix": time(), "device": device, "shards": []}
  progress_path = output / "progress.jsonl"
  progress = _jsonl(progress_path) if progress_path.is_file() else []
  total_forwards = 0
  runners: dict[str, tuple[dict[str, Any], Runner, dict[str, Any]]] = {}
  recognizer = None
  shared = None
  for model in config["models"]:
    specification = _materialize_model(model, output)
    runner = Runner(
      specification,
      device,
      cache_dir,
      recognizer=recognizer,
      observe=shared,
    )
    if recognizer is None:
      recognizer = runner.recognizer
      shared = SharedObservationCache(recognizer, maximum_entries=maximum_entries)
      runner.observe = shared
    acoustic_spec = getattr(runner.model, "acoustic_spec", None) or {}
    shuffled = (
      acoustic_spec.get("shuffle") and runner.model.acoustic_encoder is not None
    )
    if model["name"] == "C-shuffled" and not shuffled:
      raise ValueError("C-shuffled requires an active shuffled acoustic encoder")
    if shuffled:
      seed = runner.context.get("evaluation_seed")
      configured_seed = model.get("evaluation_seed", seed)
      if type(configured_seed) is not int or (
        seed is not None and seed != configured_seed
      ):
        raise ValueError(
          "Supply the verified Phase 3C evaluation_seed for this shuffled bundle"
        )
      runner.context["evaluation_seed"] = configured_seed
    frozen_decoder = dict(runner.context.get("decoder", {}))
    runners[model["name"]] = (model, runner, frozen_decoder)

  by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
  for row in perturbation_rows:
    by_condition[row["condition"]].append(row)
  expected_conditions = (
    {"clean"} if clean_only else {spec["id"] for spec in conditions(config)}
  )
  if by_condition.keys() != expected_conditions:
    raise ValueError("Perturbation manifest does not match the configured conditions")
  for condition, condition_rows in sorted(by_condition.items()):
    condition_rows.sort(key=lambda row: row["utt_id"])
    if (
      len(condition_rows) != len(expected_ids)
      or {row["utt_id"] for row in condition_rows} != expected_ids
    ):
      raise ValueError(
        f"Incomplete or duplicate perturbation membership for {condition}"
      )
    condition_identity = {
      **identity,
      "condition_fingerprint": sha256_json(condition_rows),
    }
    pending: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for model_name, (model, runner, frozen_decoder) in runners.items():
      for decoder in model.get("decoder_modes", ["greedy"]):
        if decoder not in {"greedy", "calibrated"}:
          raise ValueError(f"{model['name']}: unknown decoder mode {decoder!r}")
        if decoder == "calibrated" and not frozen_decoder:
          raise ValueError(
            f"{model['name']}: calibrated mode requested without frozen calibration"
          )
        destination = _shard_path(output, model_name, decoder, condition)
        if prediction_shard_complete(
          destination,
          expected_ids,
          {**condition_identity, "model_fingerprint": runner.fingerprint},
        ):
          existing = _jsonl(destination)
          profile["shards"].append(
            {
              "path": str(destination),
              "status": "resumed",
              "rows": len(existing),
            }
          )
          continue
        if not clean_only and condition == "clean":
          raise ValueError(
            f"{destination}: full inference requires the validated clean shard"
          )
        pending[(model_name, decoder)] = []
    if not pending:
      continue
    started = perf_counter()
    for index, perturbation_row in enumerate(condition_rows, 1):
      cohort_row = cohort_by_id[perturbation_row["utt_id"]]
      if perturbation_row["source_waveform_sha256"] != cohort_row["waveform_sha256"]:
        raise ValueError(
          f"{cohort_row['utt_id']}: perturbation source identity mismatch"
        )
      with np.load(cache_root / perturbation_row["cache_path"]) as archive:
        samples = archive["samples"]
      if _array_sha256(samples) != perturbation_row["transformed_waveform_sha256"]:
        raise ValueError(
          f"{cohort_row['utt_id']}: cached perturbation checksum changed"
        )
      total_forwards += 1
      for (model_name, decoder), predictions in pending.items():
        model, runner, frozen_decoder = runners[model_name]
        runner.context["decoder"] = {} if decoder == "greedy" else frozen_decoder
        report = runner.window(
          samples,
          {
            "sample_rate": 16000,
            "frames": len(samples),
            "channels": 1,
          },
          False,
          evaluation_record=cohort_row["source_record"],
        )
        phones, excluded = _restrict_unknown(report, cohort_row, perturbation_row)
        predictions.append(
          {
            "schema": SCHEMA,
            **condition_identity,
            "model": model_name,
            "model_kind": runner.context.get("kind", "original"),
            "model_fingerprint": runner.fingerprint,
            "experiment": runner.context.get("experiment"),
            "decoder_mode": decoder,
            "decoder": runner.context.get("decoder", {}),
            "utt_id": cohort_row["utt_id"],
            "recording_id": cohort_row["recording_id"],
            "recording_cluster": cohort_row["recording_cluster"],
            "speaker_id": cohort_row.get("speaker_id"),
            "language": cohort_row["language"],
            "cohort": cohort_row["cohort"],
            "duration_sec": perturbation_row["transformed_duration_sec"],
            "phone_duration_sec": cohort_row.get("phone_duration_sec"),
            "condition": condition,
            "perturbation_type": perturbation_row["perturbation_type"],
            "severity": perturbation_row["severity"],
            "reference_validity_policy": perturbation_row["reference_validity_policy"],
            "may_alter_phonetic_identity": perturbation_row[
              "may_alter_phonetic_identity"
            ],
            "reference_tokens": cohort_row["reference_tokens"],
            "hypothesis_tokens": phones,
            "unknown_region_predictions_excluded": excluded,
            "audio_sha256": cohort_row["audio_sha256"],
            "waveform_sha256": cohort_row["waveform_sha256"],
            "transformed_waveform_sha256": perturbation_row[
              "transformed_waveform_sha256"
            ],
            "context_fingerprint": cohort_row["context_fingerprint"],
            "emissions": report.get("emissions", []),
          }
        )
        progress.append(
          {
            "unix": time(),
            "stage": "clean-inference" if clean_only else "inference",
            "model": model_name,
            "decoder": decoder,
            "condition": condition,
            "completed": index,
            "total": len(condition_rows),
          }
        )
      _write_jsonl(progress_path, progress)
    for (model_name, decoder), predictions in pending.items():
      destination = _shard_path(output, model_name, decoder, condition)
      _write_jsonl(destination, predictions)
      profile["shards"].append(
        {
          "path": str(destination),
          "status": "completed",
          "rows": len(predictions),
          "seconds": perf_counter() - started,
        }
      )
  profile.update(finished_unix=time(), backbone_forward_calls=total_forwards)
  atomic_write_json(
    output / ("clean_profile.json" if clean_only else "profile.json"), profile
  )
  return profile


def _prediction_groups(
  output: Path,
) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
  groups = {}
  for path in sorted((output / "predictions").glob("*/*/*.jsonl")):
    rows = _jsonl(path)
    if rows:
      key = (rows[0]["model"], rows[0]["decoder_mode"], rows[0]["condition"])
      groups[key] = rows
  if not groups:
    raise ValueError("No prediction shards are available")
  return groups


def _decoder_settings(decoder):
  defaults = {
    "decoder": "greedy",
    "temperature": 1.0,
    "blank_bias": 0.0,
    "nonblank_bias": 0.0,
    "blank_odds_scale": 1.0,
    "token_prune": None,
  }
  settings = {name: decoder.get(name, value) for name, value in defaults.items()}
  if settings["decoder"] == "beam":
    settings["beam_width"] = decoder["beam_width"]
  return settings


def _historical_source(model):
  historical = model.get("equivalence_predictions")
  if not historical and Path(model.get("source", "original")).is_dir():
    historical = Path(model["source"]) / "evaluate.json"
  if not historical:
    raise ValueError(
      f"{model['name']}: equivalence_predictions is required; fail-closed"
    )
  return Path(historical).expanduser().resolve()


def _historical_rows(model, path, artifacts):
  """Read saved evaluation predictions and preserve the frozen decoder contract."""
  if path.suffix == ".jsonl":
    return artifacts[path]
  value = artifacts[path]
  if value["partition"] != "development":
    raise ValueError(
      f"{path}: clean equivalence requires saved development predictions"
    )
  experiment = model.get("experiment", model["name"])
  if model.get("source") == "original":
    experiment = "B0"
  greedy = value["primary_greedy_results"][experiment]["rows"]
  rows = [{**row, "decoder_mode": "greedy", "decoder": {}} for row in greedy]
  if "calibrated" in model.get("decoder_modes", ["greedy"]):
    frozen = artifacts[path.with_name("calibrate.json")]["experiments"][experiment][
      "selected"
    ]
    calibrated = value["decoder_calibrated_results"].get(experiment)
    if calibrated is None:
      if _decoder_settings(frozen) != _decoder_settings({}):
        raise ValueError(
          f"{experiment}: nonidentity calibration has no saved predictions"
        )
      calibrated = {"rows": greedy}
    rows.extend(
      {**row, "decoder_mode": "calibrated", "decoder": frozen}
      for row in calibrated["rows"]
    )
  return rows


def _clean_shards(config, output):
  return {
    (model["name"], decoder): _shard_path(output, model["name"], decoder, "clean")
    for model in config["models"]
    for decoder in model.get("decoder_modes", ["greedy"])
  }


def validate_clean_equivalence(config: dict[str, Any], output: Path) -> dict[str, Any]:
  cohort = _jsonl(output / "cohort.jsonl")
  identity = _prediction_identity(config, cohort)
  expected_ids = {row["utt_id"] for row in cohort}
  shards = _clean_shards(config, output)
  artifacts = {}
  clean_digests = {}
  results = []
  for model in config["models"]:
    historical = _historical_source(model)
    if historical not in artifacts:
      artifacts[historical] = (_jsonl if historical.suffix == ".jsonl" else _json)(
        historical
      )
    if historical.suffix != ".jsonl" and "calibrated" in model.get(
      "decoder_modes", ["greedy"]
    ):
      calibration = historical.with_name("calibrate.json")
      if calibration not in artifacts:
        artifacts[calibration] = _json(calibration)
    historical_rows = _historical_rows(model, historical, artifacts)
    historical_by_key = {}
    for row in historical_rows:
      key = (
        str(row.get("utt_id") or row.get("recording_id")),
        str(row.get("decoder_mode", "greedy")),
      )
      if key in historical_by_key:
        raise ValueError(f"{historical}: duplicate historical prediction for {key}")
      historical_by_key[key] = row
    for decoder in model.get("decoder_modes", ["greedy"]):
      path = shards[(model["name"], decoder)]
      discrepancies = []
      complete = prediction_shard_complete(path, expected_ids, identity)
      clean = _jsonl(path) if path.is_file() else []
      if complete:
        clean_digests[str(path.relative_to(output))] = file_sha256(path)
      else:
        discrepancies.append({"reason": "missing_stale_or_incomplete_clean_shard"})
      for row in clean:
        expected = historical_by_key.get((row["utt_id"], decoder))
        if expected is None:
          discrepancies.append(
            {"utt_id": row["utt_id"], "reason": "missing_historical_prediction"}
          )
          continue
        expected_tokens = expected.get(
          "hypothesis_tokens", expected.get("prediction_phones", expected.get("phones"))
        )
        if expected_tokens != row["hypothesis_tokens"]:
          discrepancies.append(
            {
              "utt_id": row["utt_id"],
              "reason": "token_mismatch",
              "expected": expected_tokens,
              "observed": row["hypothesis_tokens"],
            }
          )
        for field in (
          "reference_tokens",
          "recording_cluster",
          "cohort",
          "audio_sha256",
          "waveform_sha256",
          "context_fingerprint",
        ):
          if field in expected and expected[field] != row.get(field):
            discrepancies.append(
              {"utt_id": row["utt_id"], "reason": f"{field}_mismatch"}
            )
        if "decoder" in expected and _decoder_settings(
          expected["decoder"]
        ) != _decoder_settings(row.get("decoder", {})):
          discrepancies.append(
            {"utt_id": row["utt_id"], "reason": "frozen_decoder_mismatch"}
          )
      results.append(
        {
          "model": model["name"],
          "decoder_mode": decoder,
          "rows": len(clean),
          "discrepancies": discrepancies,
          "equivalent": not discrepancies and len(clean) > 0,
        }
      )
  report = {
    "schema": SCHEMA,
    **identity,
    "contract": "exact clean token and context equivalence",
    "clean_shards": clean_digests,
    "historical_artifacts": {str(path): file_sha256(path) for path in artifacts},
    "results": results,
  }
  atomic_write_json(output / "clean_equivalence.json", report)
  failures = [row for row in results if not row["equivalent"]]
  if failures:
    failed_names = [(row["model"], row["decoder_mode"]) for row in failures]
    raise RuntimeError(f"Clean prediction equivalence failed: {failed_names}")
  return report


def _require_clean_equivalence(config, output, *, identity=None):
  path = output / "clean_equivalence.json"
  if not path.is_file():
    raise ValueError("Run clean-inference and equivalence before robustness stages")
  report = _json(path)
  identity = identity or _prediction_identity(config, _jsonl(output / "cohort.jsonl"))
  paths = {
    str(path.relative_to(output)) for path in _clean_shards(config, output).values()
  }
  if (
    any(report.get(key) != value for key, value in identity.items())
    or not report["results"]
    or not all(row["equivalent"] for row in report["results"])
    or set(report["clean_shards"]) != paths
    or any(
      not (output / name).is_file() or file_sha256(output / name) != digest
      for name, digest in report["clean_shards"].items()
    )
    or any(
      not Path(name).is_file() or file_sha256(name) != digest
      for name, digest in report["historical_artifacts"].items()
    )
  ):
    raise ValueError(
      "Clean equivalence receipt is stale or failed; rerun clean validation"
    )


def _duration_bin(value: float) -> str:
  return (
    "<1s" if value < 1 else "1-3s" if value < 3 else "3-8s" if value < 8 else ">=8s"
  )


def _phone_duration_bin(value: float | None) -> str:
  if value is None:
    return "unavailable"
  return (
    "<50ms"
    if value < 0.05
    else "50-100ms"
    if value < 0.1
    else "100-200ms"
    if value < 0.2
    else ">=200ms"
  )


def _score_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
  result = []
  for row in rows:
    metrics = token_metrics(
      row["reference_tokens"], row["hypothesis_tokens"], features=True
    )
    result.append(
      {
        **row,
        **metrics,
        "empty_prediction": not row["hypothesis_tokens"],
        "duration_bin": _duration_bin(float(row["duration_sec"])),
        "phone_duration_bin": _phone_duration_bin(row.get("phone_duration_sec")),
      }
    )
  return result


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
  dimensions = {
    "language": lambda row: row["language"],
    "recording_cluster": lambda row: row["recording_cluster"],
    "cohort": lambda row: row["cohort"],
    "audio_duration": lambda row: row["duration_bin"],
    "phone_duration": lambda row: row["phone_duration_bin"],
  }
  strata = {}
  for name, key in dimensions.items():
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
      groups[str(key(row))].append(row)
    strata[name] = {label: aggregate(group) for label, group in sorted(groups.items())}
  phone_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
  for row in rows:
    for phone in sorted(set(row["reference_tokens"])):
      phone_groups[phone].append(row)
  return {
    "overall": aggregate(rows),
    "empty_prediction_rate": sum(row["empty_prediction"] for row in rows) / len(rows)
    if rows
    else None,
    "strata": {
      **strata,
      "phone_identity": {
        phone: aggregate(group) for phone, group in sorted(phone_groups.items())
      },
    },
    "articulatory_errors": feature_error_analysis(
      [(row["reference_tokens"], row["hypothesis_tokens"]) for row in rows]
    ),
  }


def _scored_report(
  scored_groups: dict[tuple[str, str, str], list[dict[str, Any]]],
) -> dict[str, Any]:
  report = {"schema": SCHEMA, "models": {}}
  for (model, decoder, condition), scored in sorted(scored_groups.items()):
    report["models"].setdefault(model, {}).setdefault(decoder, {})[condition] = (
      _summary(scored)
    )
  for model, decoders in report["models"].items():
    for decoder, values in decoders.items():
      clean = values.get("clean")
      if clean is None:
        raise ValueError(f"{model}/{decoder}: clean condition is missing")
      base = clean["overall"]["micro"]
      for _condition, value in values.items():
        current = value["overall"]["micro"]
        value["robustness"] = {
          key: {
            "clean": base[key],
            "perturbed": current[key],
            "absolute_degradation_pp": current[key] - base[key]
            if current[key] is not None and base[key] is not None
            else None,
            "relative_degradation": (current[key] - base[key]) / base[key]
            if current[key] is not None and base[key] not in {None, 0}
            else None,
          }
          for key in (
            "per",
            "pfer",
            "substitution_rate",
            "insertion_rate",
            "deletion_rate",
          )
        }
        clean_rows = scored_groups[(model, decoder, "clean")]
        changed_rows = scored_groups[(model, decoder, _condition)]
        clean_by_id = {row["utt_id"]: row for row in clean_rows}
        changed_by_id = {row["utt_id"]: row for row in changed_rows}
        mutual_ids = sorted(
          key
          for key in set(clean_by_id) & set(changed_by_id)
          if clean_by_id[key]["fed"] is not None
          and changed_by_id[key]["fed"] is not None
        )
        if mutual_ids:
          clean_pfer = aggregate([clean_by_id[key] for key in mutual_ids])["micro"][
            "pfer"
          ]
          changed_pfer = aggregate([changed_by_id[key] for key in mutual_ids])["micro"][
            "pfer"
          ]
          value["robustness"]["pfer"] = {
            "clean": clean_pfer,
            "perturbed": changed_pfer,
            "absolute_degradation_pp": changed_pfer - clean_pfer,
            "relative_degradation": (
              (changed_pfer - clean_pfer) / clean_pfer if clean_pfer else None
            ),
            "mutually_feature_supported_examples": len(mutual_ids),
          }
        clean_dimensions = clean["articulatory_errors"]["dimensions"]
        current_dimensions = value["articulatory_errors"]["dimensions"]
        value["articulatory_degradation"] = {
          dimension: (
            current_dimensions[dimension]["error_rate"]
            - clean_dimensions[dimension]["error_rate"]
            if current_dimensions[dimension]["error_rate"] is not None
            and clean_dimensions[dimension]["error_rate"] is not None
            else None
          )
          for dimension in clean_dimensions
        }
  return report


def score(config: dict[str, Any], output: Path) -> dict[str, Any]:
  groups = _prediction_groups(output)
  expected = {
    (model["name"], decoder, spec["id"])
    for model in config["models"]
    for decoder in model.get("decoder_modes", ["greedy"])
    for spec in conditions(config)
  }
  if groups.keys() != expected:
    raise ValueError("Run full inference before scoring the configured conditions")
  scored_root = output / "local" / "scored"
  scored_groups = {}
  for (model, decoder, condition), rows in sorted(groups.items()):
    scored = _score_rows(rows)
    scored_groups[(model, decoder, condition)] = scored
    _write_jsonl(
      scored_root / _safe(model) / _safe(decoder) / f"{_safe(condition)}.jsonl", scored
    )
  report = _scored_report(scored_groups)
  atomic_write_json(output / "metrics.json", report)
  return report


def _micro(rows: list[dict[str, Any]], metric: str) -> float:
  value = aggregate(rows)["micro"][metric]
  if value is None:
    raise ValueError(f"No supported denominator for {metric}")
  return float(value)


def _matched(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
  result = {row["utt_id"]: row for row in rows}
  if len(result) != len(rows):
    raise ValueError("Statistical comparison has duplicate utterance IDs")
  return result


def difference_in_degradation(
  model_perturbed: list[dict[str, Any]],
  model_clean: list[dict[str, Any]],
  control_perturbed: list[dict[str, Any]],
  control_clean: list[dict[str, Any]],
  *,
  metric: str = "per",
  repetitions: int = 2000,
  seed: int = 0,
) -> dict[str, Any]:
  """Four-way cluster bootstrap using one cluster draw for all predictions."""
  if repetitions < 1:
    raise ValueError("Bootstrap repetitions must be positive")
  maps = [
    _matched(rows)
    for rows in (model_perturbed, model_clean, control_perturbed, control_clean)
  ]
  ids = set(maps[0])
  if any(set(value) != ids for value in maps[1:]):
    raise ValueError("Difference-in-degradation requires identical membership")
  for key in ids:
    for value in maps[1:]:
      validate_identity(maps[0][key], value[key])
    if maps[0][key].get("transformed_waveform_sha256") != maps[2][key].get(
      "transformed_waveform_sha256"
    ):
      raise ValueError(f"{key}: perturbed waveform identity differs across models")
    if maps[1][key].get("transformed_waveform_sha256") != maps[3][key].get(
      "transformed_waveform_sha256"
    ):
      raise ValueError(f"{key}: clean waveform identity differs across models")
  if metric in {"pfer", "fed"}:
    ids = {
      key for key in ids if all(value[key].get("fed") is not None for value in maps)
    }
    if not ids:
      raise ValueError("No mutually feature-supported four-way intersection")
  cluster_ids: dict[str, list[str]] = defaultdict(list)
  for key in sorted(ids):
    cluster_ids[str(maps[0][key]["recording_cluster"])].append(key)
  clusters = sorted(cluster_ids)

  def value(sample_ids: list[str]) -> float:
    arrays = [[mapping[key] for key in sample_ids] for mapping in maps]
    return (_micro(arrays[0], metric) - _micro(arrays[1], metric)) - (
      _micro(arrays[2], metric) - _micro(arrays[3], metric)
    )

  observed = value(sorted(ids))
  rng = np.random.default_rng(seed)
  samples = np.empty(repetitions, dtype=float)
  absolute_samples = np.empty(repetitions, dtype=float)
  observed_arrays = [[mapping[key] for key in sorted(ids)] for mapping in maps]
  absolute_observed = _micro(observed_arrays[0], metric) - _micro(
    observed_arrays[2], metric
  )
  for index in range(repetitions):
    selected = rng.choice(clusters, size=len(clusters), replace=True)
    sample_ids = [key for cluster in selected for key in cluster_ids[str(cluster)]]
    samples[index] = value(sample_ids)
    arrays = [[mapping[key] for key in sample_ids] for mapping in maps]
    absolute_samples[index] = _micro(arrays[0], metric) - _micro(arrays[2], metric)
  low, high = np.quantile(samples, [0.025, 0.975])
  absolute_low, absolute_high = np.quantile(absolute_samples, [0.025, 0.975])
  centered = samples - observed
  p_value = min(
    1.0,
    2
    * min(
      float(np.mean(centered <= -abs(observed))),
      float(np.mean(centered >= abs(observed))),
    ),
  )
  return {
    "metric": metric,
    "difference_in_degradation_pp": observed,
    "absolute_perturbed_difference_pp": absolute_observed,
    "absolute_perturbed_ci95_low": float(absolute_low),
    "absolute_perturbed_ci95_high": float(absolute_high),
    "interpretation": "negative means the model degraded less than the control",
    "ci95_low": float(low),
    "ci95_high": float(high),
    "nominal_p_value": p_value,
    "bootstrap_repetitions": repetitions,
    "seed": seed,
    "independent_recording_clusters": len(clusters),
    "cluster_warning": (
      "Fewer than 20 independent clusters; confidence intervals may be unstable."
    )
    if len(clusters) < 20
    else None,
    "mutually_supported_examples": len(ids),
  }


def _holm(rows: list[dict[str, Any]]) -> None:
  ordered = sorted(enumerate(rows), key=lambda item: item[1]["nominal_p_value"])
  count = len(rows)
  running = 0.0
  for rank, (index, row) in enumerate(ordered):
    running = max(running, min(1.0, (count - rank) * row["nominal_p_value"]))
    rows[index]["holm_adjusted_p_value"] = running


def _analysis_report(
  config: dict[str, Any],
  scored: dict[tuple[str, str, str], list[dict[str, Any]]],
) -> dict[str, Any]:
  repetitions = int(config.get("bootstrap", {}).get("repetitions", 2000))
  seed = int(config.get("bootstrap", {}).get("seed", config["run"].get("seed", 0)))
  comparisons = []
  for family in config.get("comparisons", []):
    model, control = family["model"], family["control"]
    decoder = family.get("decoder_mode", "greedy")
    family_rows = []
    condition_names = sorted(
      {
        key[2]
        for key in scored
        if key[0] == model and key[1] == decoder and key[2] != "clean"
      }
    )
    for condition in condition_names:
      for metric in family.get(
        "metrics",
        ["per", "pfer", "substitution_rate", "insertion_rate", "deletion_rate"],
      ):
        try:
          result = difference_in_degradation(
            scored[(model, decoder, condition)],
            scored[(model, decoder, "clean")],
            scored[(control, decoder, condition)],
            scored[(control, decoder, "clean")],
            metric=metric,
            repetitions=repetitions,
            seed=seed,
          )
        except ValueError as exc:
          result = {"metric": metric, "unsupported": str(exc)}
        family_rows.append(
          {
            "family": family.get("family", f"{model}-vs-{control}"),
            "model": model,
            "control": control,
            "decoder_mode": decoder,
            "condition": condition,
            **result,
          }
        )
    comparisons.extend(family_rows)
  adjustment_families: dict[str, list[dict[str, Any]]] = defaultdict(list)
  for row in comparisons:
    if "nominal_p_value" in row:
      adjustment_families[row["family"]].append(row)
  for family_rows in adjustment_families.values():
    _holm(family_rows)
  report = {
    "schema": SCHEMA,
    "bootstrap": {
      "repetitions": repetitions,
      "seed": seed,
      "cluster": "recording_cluster",
    },
    "multiple_comparison_adjustment": (
      "Holm within each configured model-control family"
    ),
    "comparisons": comparisons,
    "cross_cohort_ranking_prohibited": True,
  }
  return report


def analyze(config: dict[str, Any], output: Path) -> dict[str, Any]:
  root = output / "local" / "scored"
  scored = {}
  for path in sorted(root.glob("*/*/*.jsonl")):
    rows = _jsonl(path)
    scored[(rows[0]["model"], rows[0]["decoder_mode"], rows[0]["condition"])] = rows
  report = _analysis_report(config, scored)
  atomic_write_json(output / "paired_comparisons.json", report)
  return report


def _summary_csv(metrics: dict[str, Any], paired: dict[str, Any]) -> str:
  effects = {
    (row["model"], row["decoder_mode"], row["condition"], row["metric"]): row
    for row in paired["comparisons"]
    if "difference_in_degradation_pp" in row
  }
  stream = io.StringIO()
  writer = csv.DictWriter(stream, fieldnames=SUMMARY_CSV_FIELDS)
  writer.writeheader()
  for model, decoders in sorted(metrics["models"].items()):
    for decoder, conditions_ in sorted(decoders.items()):
      for condition, summary in sorted(conditions_.items()):
        if condition == "clean":
          continue
        for metric, values in summary["robustness"].items():
          fields = set(values)
          required = set(ROBUSTNESS_METRIC_FIELDS[:4])
          unknown = fields - set(ROBUSTNESS_METRIC_FIELDS)
          missing = required - fields
          if unknown or missing:
            raise ValueError(
              f"{model}/{decoder}/{condition}/{metric}: robustness CSV field "
              f"mismatch; missing={sorted(missing)}, unknown={sorted(unknown)}"
            )
          effect = effects.get((model, decoder, condition, metric), {})
          writer.writerow(
            {
              "model": model,
              "decoder_mode": decoder,
              "condition": condition,
              "metric": metric,
              **values,
              "robustness_vs_control_pp": effect.get("difference_in_degradation_pp"),
              "ci95_low": effect.get("ci95_low"),
              "ci95_high": effect.get("ci95_high"),
              "clusters": effect.get("independent_recording_clusters"),
            }
          )
  return stream.getvalue()


def _figures(
  metrics: dict[str, Any], paired: dict[str, Any], output: Path
) -> list[str]:
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  figure_root = output / "figures"
  figure_root.mkdir(parents=True, exist_ok=True)
  figures = []
  for metric, label in (
    ("per", "PER"),
    ("pfer", "PFER"),
    ("deletion_rate", "Deletion rate"),
  ):
    labels, values = [], []
    for model, decoders in sorted(metrics["models"].items()):
      for decoder, condition_values in sorted(decoders.items()):
        for condition, summary in sorted(condition_values.items()):
          if condition == "clean":
            continue
          value = summary["robustness"][metric]["absolute_degradation_pp"]
          if value is not None:
            labels.append(f"{model}/{decoder}\n{condition}")
            values.append(value)
    if values:
      fig, axis = plt.subplots(figsize=(max(8, len(values) * 0.5), 5))
      axis.bar(np.arange(len(values)), values)
      axis.axhline(0, color="black", linewidth=0.8)
      axis.set_ylabel(f"{label} degradation (percentage points)")
      axis.set_xticks(np.arange(len(values)), labels, rotation=75, ha="right")
      fig.tight_layout()
      path = figure_root / f"{metric}_degradation.png"
      fig.savefig(path, dpi=160)
      plt.close(fig)
      figures.append(str(path.relative_to(output)))
  effects = [
    row
    for row in paired["comparisons"]
    if row.get("metric") == "per" and "difference_in_degradation_pp" in row
  ]
  if effects:
    fig, axis = plt.subplots(figsize=(9, max(4, len(effects) * 0.35)))
    y = np.arange(len(effects))
    centers = np.asarray([row["difference_in_degradation_pp"] for row in effects])
    axis.errorbar(
      centers,
      y,
      xerr=[
        centers - np.asarray([row["ci95_low"] for row in effects]),
        np.asarray([row["ci95_high"] for row in effects]) - centers,
      ],
      fmt="o",
    )
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_yticks(
      y, [f"{row['model']} vs {row['control']}: {row['condition']}" for row in effects]
    )
    axis.set_xlabel("Difference in PER degradation (percentage points)")
    fig.tight_layout()
    path = figure_root / "paired_robustness_effects.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    figures.append(str(path.relative_to(output)))

  labels, values = [], []
  cohort_labels, cohort_values = [], []
  articulation: dict[str, list[float]] = defaultdict(list)
  for model, decoders in sorted(metrics["models"].items()):
    for decoder, condition_values in sorted(decoders.items()):
      clean = condition_values["clean"]
      for condition, summary in sorted(condition_values.items()):
        if condition == "clean":
          continue
        absolute = summary["overall"]["micro"]["per"]
        if absolute is not None:
          labels.append(f"{model}/{decoder}\n{condition}")
          values.append(absolute)
        for cohort_name, cohort_summary in summary["strata"]["cohort"].items():
          clean_summary = clean["strata"]["cohort"].get(cohort_name)
          if clean_summary is None:
            continue
          changed = cohort_summary["micro"]["per"]
          baseline = clean_summary["micro"]["per"]
          if changed is not None and baseline is not None:
            cohort_labels.append(f"{model}/{decoder}\n{condition}\n{cohort_name}")
            cohort_values.append(changed - baseline)
        for dimension, value in summary["articulatory_degradation"].items():
          if value is not None:
            articulation[dimension].append(value * 100)
  if values:
    fig, axis = plt.subplots(figsize=(max(8, len(values) * 0.5), 5))
    axis.bar(np.arange(len(values)), values)
    axis.set_ylabel("Absolute perturbed PER (%)")
    axis.set_xticks(np.arange(len(values)), labels, rotation=75, ha="right")
    fig.tight_layout()
    path = figure_root / "absolute_perturbed_performance.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    figures.append(str(path.relative_to(output)))
  if cohort_values:
    fig, axis = plt.subplots(figsize=(max(8, len(cohort_values) * 0.5), 5))
    axis.bar(np.arange(len(cohort_values)), cohort_values)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_ylabel("PER degradation (percentage points)")
    axis.set_xticks(
      np.arange(len(cohort_values)), cohort_labels, rotation=75, ha="right"
    )
    fig.tight_layout()
    path = figure_root / "full_utterance_vs_known_span.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    figures.append(str(path.relative_to(output)))
  if articulation:
    articulation_labels = sorted(articulation)
    articulation_values = [
      float(np.mean(articulation[label])) for label in articulation_labels
    ]
    fig, axis = plt.subplots(figsize=(10, 5))
    axis.bar(np.arange(len(articulation_labels)), articulation_values)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_ylabel("Mean articulatory error degradation (percentage points)")
    axis.set_xticks(
      np.arange(len(articulation_labels)),
      articulation_labels,
      rotation=60,
      ha="right",
    )
    fig.tight_layout()
    path = figure_root / "articulatory_error_breakdown.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    figures.append(str(path.relative_to(output)))
  return figures


def report(
  config: dict[str, Any], output: Path, *, recovery: dict[str, Any] | None = None
) -> dict[str, Any]:
  metrics = _json(output / "metrics.json")
  paired = _json(output / "paired_comparisons.json")
  cohort = _json(output / "cohort_summary.json")
  preflight_report = _json(output / "preflight.json")
  csv_text = _summary_csv(metrics, paired)
  atomic_write_text(output / "robustness_summary.csv", csv_text)
  figures = _figures(metrics, paired, output)
  warnings = sorted(
    {
      row["cluster_warning"]
      for row in paired["comparisons"]
      if row.get("cluster_warning")
    }
  )
  cluster_line = (
    "- Examples / independent recording clusters: "
    f"{cohort['examples']} / {cohort['independent_recording_clusters']}"
  )
  language_line = "- Languages: " + json.dumps(
    cohort["languages"], ensure_ascii=False, sort_keys=True
  )
  lines = [
    "# AcousticXEUS standalone robustness evaluation",
    "",
    f"- Mode: **{cohort['label']}** (development data; not protected final testing)",
    f"- Cohort fingerprint: `{cohort['cohort_fingerprint']}`",
    cluster_line,
    language_line,
    f"- Models: {', '.join(model['name'] for model in preflight_report['models'])}",
    "- Phonetic-sensitivity transformations are reference-conditioned sensitivity "
    "results, not invariance claims.",
    "- Absolute perturbed performance and degradation are both included in "
    "`robustness_summary.csv`.",
    "",
    "## Warnings",
    "",
    *(f"- {warning}" for warning in warnings),
    "- Results from different cohort fingerprints must not be directly ranked.",
    "",
    "## Figures",
    "",
    *(f"- `{path}`" for path in figures),
    "",
    "## Artifact policy",
    "",
    "The report, summary CSV, paired comparisons, and figures are publication-safe "
    "summaries. Metrics with recording strata, paths, waveform caches, deployment "
    "bundles, scored rows, and raw predictions require local handling.",
  ]
  atomic_write_text(output / "robustness_report.md", "\n".join(lines) + "\n")
  readiness = {
    "schema": SCHEMA,
    "status": "complete",
    "configuration_fingerprint": sha256_json(config),
    "cohort_fingerprint": cohort["cohort_fingerprint"],
    "clean_equivalence": "passed",
    "protected_data": False,
    "publication_safe": [
      "readiness.json",
      "paired_comparisons.json",
      "robustness_summary.csv",
      "robustness_report.md",
      "figures/",
    ],
    "local_only": [
      "cohort.jsonl",
      "perturbations.jsonl",
      "clean_perturbations.jsonl",
      "clean_equivalence.json",
      "clean_profile.json",
      "predictions/",
      "local/",
      "progress.jsonl",
      "profile.json",
      "preflight.json",
      "cohort_summary.json",
      "metrics.json",
    ],
  }
  if recovery is not None:
    readiness["reporting_recovery"] = recovery
  atomic_write_json(output / "readiness.json", readiness)
  return readiness


def _validate_recovery_manifest(
  path: Path,
  expected_conditions: dict[str, dict[str, Any]],
  expected_ids: set[str],
  cohort_by_id: dict[str, dict[str, Any]],
  identity: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
  rows = _jsonl(path)
  grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
  for row in rows:
    grouped[str(row.get("condition"))].append(row)
  if grouped.keys() != expected_conditions.keys():
    raise ValueError(f"{path}: conditions do not match the completed run")
  for condition, condition_rows in grouped.items():
    ids = [str(row.get("utt_id")) for row in condition_rows]
    if len(ids) != len(expected_ids) or set(ids) != expected_ids:
      raise ValueError(f"{path}: incomplete or duplicate membership for {condition}")
    expected_configuration = sha256_json(
      {
        "condition": expected_conditions[condition],
        "implementation": identity["implementation_fingerprint"],
        "sample_rate": 16000,
        "music_asset": (
          condition_rows[0].get("music_asset")
          if expected_conditions[condition]["name"] == "background_music"
          else None
        ),
      }
    )
    for row in condition_rows:
      cohort = cohort_by_id[str(row["utt_id"])]
      if (
        row.get("implementation_fingerprint")
        != identity["implementation_fingerprint"]
        or row.get("configuration_fingerprint") != expected_configuration
        or row.get("cohort_fingerprint") != identity["cohort_fingerprint"]
        or row.get("source_waveform_sha256") != cohort["waveform_sha256"]
      ):
        raise ValueError(f"{path}: stale provenance for {row['utt_id']}/{condition}")
    condition_rows.sort(key=lambda row: row["utt_id"])
  return dict(grouped)


def _validate_reporting_recovery(
  config: dict[str, Any], output: Path
) -> dict[str, Any]:
  """Validate an old completed run without adopting the current implementation."""
  identity_path = output / "run_identity.json"
  if not identity_path.is_file():
    raise ValueError("Reporting recovery requires the original run_identity.json")
  stored = _json(identity_path)
  if stored.get("schema") != SCHEMA:
    raise ValueError("Reporting recovery does not recognize the saved run schema")
  configuration = sha256_json(config)
  if stored.get("configuration_fingerprint") != configuration:
    raise ValueError("Reporting recovery config does not match the completed run")
  original_implementation = stored.get("implementation_fingerprint")
  if not isinstance(original_implementation, str) or not original_implementation:
    raise ValueError("Saved run identity has no implementation fingerprint")

  preflight_report = _json(output / "preflight.json")
  if (
    preflight_report.get("status") != "ready"
    or preflight_report.get("configuration_fingerprint") != configuration
    or preflight_report.get("implementation_fingerprint")
    != original_implementation
  ):
    raise ValueError("Preflight provenance does not match the saved run identity")
  source_prepare = Path(str(preflight_report.get("source_prepare", "")))
  if (
    not source_prepare.is_file()
    or file_sha256(source_prepare) != preflight_report.get("source_prepare_sha256")
  ):
    raise ValueError("Preflight source cohort provenance is stale")
  cohort = _jsonl(output / "cohort.jsonl")
  if not cohort:
    raise ValueError("Reporting recovery requires the completed cohort")
  cohort_by_id = {str(row.get("utt_id")): row for row in cohort}
  if len(cohort_by_id) != len(cohort):
    raise ValueError("Completed cohort has missing or duplicate utterance IDs")
  cohort_fingerprints = {row.get("cohort_fingerprint") for row in cohort}
  if len(cohort_fingerprints) != 1:
    raise ValueError("Completed cohort has inconsistent fingerprints")
  identity = _prediction_identity(
    config, cohort, implementation=original_implementation
  )
  cohort_summary = _json(output / "cohort_summary.json")
  if (
    cohort_summary.get("cohort_fingerprint") != identity["cohort_fingerprint"]
    or cohort_summary.get("examples") != len(cohort)
  ):
    raise ValueError("Cohort summary does not match the completed cohort")
  _require_clean_equivalence(config, output, identity=identity)

  expected_ids = set(cohort_by_id)
  expected_conditions = {spec["id"]: spec for spec in conditions(config)}
  perturbations = _validate_recovery_manifest(
    output / "perturbations.jsonl",
    expected_conditions,
    expected_ids,
    cohort_by_id,
    identity,
  )
  clean_perturbations = _validate_recovery_manifest(
    output / "clean_perturbations.jsonl",
    {"clean": expected_conditions["clean"]},
    expected_ids,
    cohort_by_id,
    identity,
  )
  if clean_perturbations["clean"] != perturbations["clean"]:
    raise ValueError("Clean perturbation provenance differs between saved manifests")

  expected_groups = {
    (model["name"], decoder, spec["id"])
    for model in config["models"]
    for decoder in model.get("decoder_modes", ["greedy"])
    for spec in conditions(config)
  }
  predictions = _prediction_groups(output)
  if predictions.keys() != expected_groups:
    raise ValueError("Prediction shards do not cover the completed run")
  validated_paths = {
    identity_path,
    output / "preflight.json",
    output / "cohort.jsonl",
    output / "cohort_summary.json",
    output / "clean_equivalence.json",
    output / "clean_perturbations.jsonl",
    output / "perturbations.jsonl",
  }
  scored_groups = {}
  clean_model_fingerprints = {}
  for model, decoder, condition in expected_groups:
    if condition != "clean":
      continue
    fingerprints = {
      row.get("model_fingerprint") for row in predictions[(model, decoder, condition)]
    }
    if None in fingerprints or len(fingerprints) != 1:
      raise ValueError(f"{model}/{decoder}: inconsistent clean model fingerprint")
    clean_model_fingerprints[(model, decoder)] = next(iter(fingerprints))
  for key, rows in sorted(predictions.items()):
    model, decoder, condition = key
    condition_rows = perturbations[condition]
    condition_identity = {
      **identity,
      "condition_fingerprint": sha256_json(condition_rows),
    }
    prediction_path = _shard_path(output, model, decoder, condition)
    if not prediction_shard_complete(prediction_path, expected_ids, condition_identity):
      raise ValueError(f"{prediction_path}: stale or incomplete prediction shard")
    perturbation_by_id = {row["utt_id"]: row for row in condition_rows}
    model_fingerprints = {row.get("model_fingerprint") for row in rows}
    if model_fingerprints != {clean_model_fingerprints[(model, decoder)]}:
      raise ValueError(f"{prediction_path}: inconsistent model fingerprint")
    for row in rows:
      if (
        row.get("model") != model
        or row.get("decoder_mode") != decoder
        or row.get("condition") != condition
      ):
        raise ValueError(f"{prediction_path}: prediction path identity mismatch")
      validate_identity(cohort_by_id[row["utt_id"]], row)
      if row.get("transformed_waveform_sha256") != perturbation_by_id[
        row["utt_id"]
      ].get("transformed_waveform_sha256"):
        raise ValueError(f"{prediction_path}: transformed waveform identity mismatch")
    scored_path = (
      output
      / "local"
      / "scored"
      / _safe(model)
      / _safe(decoder)
      / f"{_safe(condition)}.jsonl"
    )
    scored = _jsonl(scored_path)
    if scored != _score_rows(rows):
      raise ValueError(f"{scored_path}: scored rows do not match saved predictions")
    scored_groups[key] = scored
    validated_paths.update({prediction_path, scored_path})

  metrics_path = output / "metrics.json"
  if _json(metrics_path) != _scored_report(scored_groups):
    raise ValueError("metrics.json does not match the validated scored rows")
  paired_path = output / "paired_comparisons.json"
  if _json(paired_path) != _analysis_report(config, scored_groups):
    raise ValueError("paired_comparisons.json does not match the validated analysis")
  validated_paths.update({metrics_path, paired_path})
  artifact_hashes = {
    str(path.relative_to(output)): file_sha256(path) for path in sorted(validated_paths)
  }
  return {
    "mode": "validated-reporting-only",
    "original_implementation_fingerprint": original_implementation,
    "reporting_implementation_fingerprint": implementation_fingerprint(),
    "validated_artifact_count": len(artifact_hashes),
    "validated_artifacts_fingerprint": sha256_json(artifact_hashes),
    "historical_fingerprints_rewritten": False,
    "inference_rerun": False,
    "perturbations_regenerated": False,
    "models_retrained": False,
  }


def recover_report(config: dict[str, Any], output: Path) -> dict[str, Any]:
  recovery = _validate_reporting_recovery(config, output)
  return report(config, output, recovery=recovery)


STAGES = (
  "preflight",
  "cohort",
  "clean-inference",
  "equivalence",
  "perturb",
  "inference",
  "score",
  "analyze",
  "report",
)
RECOVERY_STAGE = "recover-report"


def _validate_output_location(config, output):
  sources = [_source_prepare(config).parent]
  for model in config["models"]:
    source = Path(model.get("source", "original")).expanduser().resolve()
    if source.is_dir():
      sources.append(source)
  if any(output == source or source in output.parents for source in sources):
    raise ValueError("Use an output directory outside historical run directories")


def _prepare_output(config, output):
  _validate_output_location(config, output)
  output.mkdir(parents=True, exist_ok=True)
  path = output / "run_identity.json"
  identity = {
    "schema": SCHEMA,
    "configuration_fingerprint": sha256_json(config),
    "implementation_fingerprint": implementation_fingerprint(),
  }
  if path.is_file():
    if _json(path) != identity:
      raise ValueError(
        "Output belongs to a different implementation or config; use a new directory"
      )
  elif any(output.iterdir()):
    raise ValueError(
      "Existing output has no run identity; keep it and use a new directory"
    )
  else:
    atomic_write_json(path, identity)


def run_stage(
  stage: str, config: dict[str, Any], config_path: Path, output: Path
) -> Any:
  if stage == RECOVERY_STAGE:
    _validate_output_location(config, output)
    if not output.is_dir():
      raise ValueError("Reporting recovery requires a completed output directory")
    return recover_report(config, output)
  _prepare_output(config, output)
  if stage in {"perturb", "inference", "score", "analyze", "report"}:
    _require_clean_equivalence(config, output)
  if stage == "preflight":
    return preflight(config, config_path, output)
  if stage == "cohort":
    return prepare_cohort(config, output)
  if stage == "clean-inference":
    prepare_perturbations(config, output, clean_only=True)
    return run_inference(config, output, clean_only=True)
  if stage == "perturb":
    return prepare_perturbations(config, output)
  if stage == "inference":
    return run_inference(config, output)
  if stage == "equivalence":
    return validate_clean_equivalence(config, output)
  if stage == "score":
    return score(config, output)
  if stage == "analyze":
    return analyze(config, output)
  if stage == "report":
    return report(config, output)
  raise ValueError(f"Unknown stage {stage!r}")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument(
    "--stage", choices=(*STAGES, RECOVERY_STAGE, "all"), default="all"
  )
  parser.add_argument("--dry-run", action="store_true")
  args = parser.parse_args()
  config_path = Path(args.config).expanduser().resolve()
  config = load_configuration(config_path)
  if args.dry_run:
    print(json.dumps(dry_run(config, config_path), ensure_ascii=False, indent=2))
    return
  output = Path(args.output).expanduser().resolve()
  selected = STAGES if args.stage == "all" else (args.stage,)
  for stage in selected:
    print(f"[{stage}]", file=sys.stderr, flush=True)
    run_stage(stage, config, config_path, output)


if __name__ == "__main__":
  main()
