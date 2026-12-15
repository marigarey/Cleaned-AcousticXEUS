"""Run a controlled DoReCo acoustic-context and conditioned CTC diagnostic."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.artifacts import atomic_savez, atomic_write_json, sha256_json
from src.config import configure_caches, file_sha256, load_toml
from src.datasets.manifest import ManifestRecord, load_manifest
from src.datasets.partial_reference import read_rows
from src.diagnostics import context_audio, context_reporting, ctc_context
from src.diagnostics.context_audio import RATE, Condition, Target
from src.models.phoneticxeus import PhoneticXEUSRecognizer, recognizer_from_config

PROTOCOL = "doreco_acoustic_context_ctc_v1"


@dataclass(frozen=True)
class Inputs:
  spans: Path
  lineage: Path
  frozen_parent: Path
  partial_parent: Path
  pilot_membership: Path
  original_predictions: Path | None = None


def _pilot_rows(path: Path) -> dict[str, dict]:
  # Accept the exact historical IDs as an array or keyed records as JSONL.
  text = path.read_text(encoding="utf-8").strip()
  if not text.startswith("["):
    return read_rows(path)
  result = {}
  for item in json.loads(text):
    row = {"utt_id": item} if isinstance(item, str) else item
    key = row["utt_id"]
    if not isinstance(key, str) or not key or key in result:
      raise ValueError(f"Invalid or duplicate historical pilot ID: {key!r}")
    result[key] = row
  return result


def _audio_path(manifest: Path, record: ManifestRecord) -> Path:
  return (manifest.resolve().parent / Path(record.audio_path).expanduser()).resolve()


def _settings(config: dict) -> dict:
  cfg = config["experiment"]
  sizes = cfg["extensions_ms"]
  if (
    not sizes
    or any(type(x) is not int or x <= 0 for x in sizes)
    or sizes != sorted(set(sizes))
  ):
    raise ValueError("extensions_ms must be positive, sorted and unique")
  if cfg["normalization_control_ms"] not in [0, *sizes]:
    raise ValueError("normalization_control_ms must select an extension size or zero")
  if not (
    cfg["decode_validation_spans"] >= 1
    and cfg["bootstrap_repetitions"] >= 1
    and cfg["fixed_silence_sec"] >= 0
    and 0 <= cfg["silence_threshold"] <= 1
  ):
    raise ValueError(
      "Invalid decoding validation, bootstrap, padding or silence settings"
    )
  return cfg


def _event(output: Path, event: str, **fields: Any) -> None:
  record = {"time_utc": datetime.now(UTC).isoformat(), "event": event, **fields}
  with (output / "progress.jsonl").open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(record) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _compact_for_summary(row: dict) -> dict:
  """Leave detailed emissions and intermediate edit traces in the span shard."""
  for data in row["conditions"].values():
    for layer, analysis in data["layers"].items():
      analysis.pop("full_emissions", None)
      for score in analysis["scores"].values():
        score.pop("raw_prediction", None)
        score.pop("processed_prediction", None)
        if layer != "final":
          score.pop("phone_operations", None)
  return row


def _array_hash(samples: np.ndarray) -> str:
  return hashlib.sha256(np.ascontiguousarray(samples, dtype="<f4")).hexdigest()


class LogitsCache:
  def __init__(
    self, recognizer: PhoneticXEUSRecognizer, output: Path, archive_all: bool
  ):
    self.recognizer = recognizer
    self.output = output
    self.archive_all = archive_all
    self.local: dict[str, tuple[dict, dict | None]] = {}
    self.forward_calls = 0
    self.disk_hits = 0
    self.memory_hits = 0

  def get(
    self,
    condition: Condition,
    *,
    validate: bool,
    normalization_target: np.ndarray | None,
  ) -> tuple[dict, dict | None, str]:
    identity = sha256_json(
      [
        _array_hash(condition.samples),
        None if normalization_target is None else _array_hash(normalization_target),
      ]
    )
    archive = self.output / "logits" / f"{identity}.npz"
    cached = self.local.get(identity)
    if cached is not None and (not validate or cached[1] is not None):
      self.memory_hits += 1
      return *cached, identity
    if archive.is_file():
      with np.load(archive, allow_pickle=False) as data:
        upstream = json.loads(str(data["validation"]))
        if not validate or upstream is not None:
          layers = {layer: data[layer] for layer in ("4", "8", "12", "final")}
          self.local[identity] = layers, upstream
          self.disk_hits += 1
          return layers, upstream, identity
    layers, upstream = self.recognizer.diagnostic_ctc_logits(
      condition.samples,
      validate_transcription=validate,
      target_normalization_samples=normalization_target,
    )
    self.forward_calls += 1
    text = (
      {"raw_phones": upstream.raw_phones, "processed_ipa": upstream.processed_ipa}
      if upstream
      else None
    )
    self.local[identity] = layers, text
    if self.archive_all or condition.name == "full_parent":
      atomic_savez(archive, **layers, validation=np.asarray(json.dumps(text)))
    return layers, text, identity


def _analyze_condition(
  condition: Condition,
  target: Target,
  base: np.ndarray,
  cache: LogitsCache,
  settings: dict,
  spec: dict,
  *,
  validate: bool,
  control: bool = False,
) -> dict:
  from src.models.base import Transcription

  layers, verified_text, identity = cache.get(
    condition, validate=validate, normalization_target=base if control else None
  )
  upstream = Transcription(**verified_text) if verified_text is not None else None
  start, end = condition.target_start_sec, condition.target_end_sec
  samples = condition.samples
  selected = samples[round(start * RATE) : round(end * RATE)]
  if condition.name != "full_parent":
    selected = base
  scale_source = base if control else samples
  threshold = settings["silence_threshold"]
  moments = ctc_context.waveform_stats(scale_source, threshold)
  normalized = selected
  if spec["frontend_normalizes_waveform"]:
    normalized = (selected.astype(np.float64) - moments["mean"]) / np.sqrt(
      moments["variance"] + spec["waveform_layer_norm_eps"]
    )
  left, right = condition.left_native_samples, condition.right_native_samples
  planned = (
    round(condition.requested_ms * target.native_rate / 1000)
    if condition.requested_ms is not None
    else None
  )
  return {
    "waveform_sha256_float32le": _array_hash(samples),
    "logit_identity": identity,
    "upstream_transcription_verified": upstream is not None and not control,
    "normalization": "original_target_moments" if control else "upstream_input_moments",
    "geometry": {
      "model_sample_rate": RATE,
      "model_samples": len(samples),
      "target_start_sec": start,
      "target_end_sec": end,
      "requested_ms_per_side": condition.requested_ms,
      "parent_context_start_sample": condition.parent_start_sample,
      "parent_context_end_sample": target.stop + right
      if condition.parent_start_sample is not None and right is not None
      else None,
      "available_left_native_samples": left,
      "available_right_native_samples": right,
      "left_context_sec": start,
      "right_context_sec": max(0.0, len(samples) / RATE - end),
      "boundary_truncated": planned is not None and (left < planned or right < planned),
      "has_two_sided_context": bool(left and right),
    },
    "waveform": ctc_context.waveform_stats(samples, threshold),
    "target_waveform": ctc_context.waveform_stats(selected, threshold),
    "normalization_input_moments": moments,
    "normalized_target": ctc_context.waveform_stats(normalized, threshold),
    "target_waveform_difference": context_audio.target_waveform_difference(
      condition, base
    ),
    "continuous_context_resampling_difference": (
      context_audio.continuous_context_difference(condition, target, base)
      if condition.name.startswith("real_") and not control
      else None
    ),
    "layers": {
      layer: ctc_context.analyze_logits(
        values,
        spec,
        cache.recognizer.vocabulary,
        condition,
        target,
        upstream=upstream if layer == "final" else None,
        include_emissions=layer == "final",
      )
      for layer, values in layers.items()
    },
  }


def run(
  inputs: Inputs,
  config: dict,
  output: Path,
  *,
  cohort: str,
  resume: bool = False,
  smoke_limit: int | None = None,
  verify_inputs_only: bool = False,
) -> dict:
  settings = _settings(config)
  input_hashes = {
    key: file_sha256(value) for key, value in vars(inputs).items() if value is not None
  }
  for key, expected in config.get("input_sha256", {}).items():
    if input_hashes.get(key) != expected:
      raise ValueError(f"Historical {key} manifest fingerprint mismatch")
  spans = {r.utt_id: r for r in load_manifest(inputs.spans, validate_paths=False)}
  lineage = read_rows(inputs.lineage)
  parents = {
    r.utt_id: r for r in load_manifest(inputs.frozen_parent, validate_paths=False)
  }
  partial = read_rows(inputs.partial_parent)
  pilot = _pilot_rows(inputs.pilot_membership)
  predictions = (
    read_rows(inputs.original_predictions) if inputs.original_predictions else None
  )
  if not pilot or not pilot.keys() <= spans.keys() or spans.keys() != lineage.keys():
    raise ValueError("Historical pilot membership or span lineage is inconsistent")
  for key, item in pilot.items():
    if item.get("audio_sha256", spans[key].audio_sha256) != spans[key].audio_sha256:
      raise ValueError(f"Historical pilot audio fingerprint mismatch: {key}")
  membership = list(pilot if cohort == "pilot" else spans)
  if cohort not in {"pilot", "population"} or (
    smoke_limit is not None and smoke_limit < 1
  ):
    raise ValueError("Invalid cohort or smoke limit")
  if smoke_limit is not None:
    membership = membership[:smoke_limit]
  if predictions is not None and not set(membership) <= predictions.keys():
    raise ValueError("Existing predictions do not cover selected spans")

  def target_for(key: str) -> Target:
    row = lineage[key]
    parent = parents[row["parent_utt_id"]]
    span = spans[key]
    return context_audio.verified_target(
      span,
      _audio_path(inputs.spans, span),
      row,
      parent,
      _audio_path(inputs.frozen_parent, parent),
      partial[parent.utt_id],
      input_hashes["frozen_parent"],
    )

  if verify_inputs_only:
    for key in membership:
      target_for(key)
    return {
      "input_sha256": input_hashes,
      "validated_spans": len(membership),
      "cohort": cohort,
    }

  output.mkdir(parents=True, exist_ok=True)
  with (output / ".run.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    identity_file = output / "identity.json"
    implementation = [
      Path(__file__),
      Path(context_audio.__file__),
      Path(ctc_context.__file__),
      Path(context_reporting.__file__),
      Path(__file__).parents[1] / "models/phoneticxeus.py",
    ]
    identity = {
      "protocol": PROTOCOL,
      "input_sha256": input_hashes,
      "config": config,
      "implementation_sha256": [file_sha256(path) for path in implementation],
      "cohort": cohort,
      "smoke_limit": smoke_limit,
      "membership_sha256": sha256_json(membership),
    }
    prior = None
    if identity_file.exists():
      prior = json.loads(identity_file.read_text(encoding="utf-8"))
      if not resume or any(prior.get(key) != value for key, value in identity.items()):
        raise ValueError("Resume requires matching inputs, configuration and cohort")
    elif any(path.name != ".run.lock" for path in output.iterdir()):
      raise ValueError("Use a fresh context diagnostic output directory")
    first_target = target_for(membership[0])
    configure_caches(config)
    recognizer = recognizer_from_config(config)
    spec = recognizer.ctc_diagnostic_spec()
    checkpoint = recognizer.verify_checkpoint()
    runtime_identity = {
      "checkpoint_sha256": checkpoint,
      "ctc": spec,
      "device": recognizer.metadata.device,
      "config_sha256": recognizer.metadata.config_sha256,
      "vocabulary_sha256": recognizer.metadata.vocabulary_sha256,
    }
    identity.update(runtime_identity)
    if prior is not None and prior != identity:
      raise ValueError("Run-time model identity does not match the saved experiment")
    if prior is None:
      atomic_write_json(identity_file, identity)
    _event(output, "run_started", cohort=cohort, spans=len(membership), resume=resume)
    cache = LogitsCache(recognizer, output, settings["archive_all_logits"])
    run_rows = []
    validated = 0
    for index, key in enumerate(membership):
      shard = output / "spans" / f"{sha256_json(key)}.json"
      try:
        target = first_target if index == 0 else target_for(key)
        if shard.exists() and resume:
          row = json.loads(shard.read_text(encoding="utf-8"))
          if row["utt_id"] != key or row["audio_sha256"] != spans[key].audio_sha256:
            raise ValueError("Invalid completed span receipt")
          validated += sum(
            c["upstream_transcription_verified"] for c in row["conditions"].values()
          )
          run_rows.append(_compact_for_summary(row))
          _event(output, "span_resumed", utt_id=key, position=index + 1)
          continue
        cache.local.clear()
        base, conditions = context_audio.build_conditions(
          target,
          settings["extensions_ms"],
          fixed_silence_sec=settings["fixed_silence_sec"],
        )
        by_name = {}
        for condition in conditions:
          by_name[condition.name] = _analyze_condition(
            condition,
            target,
            base,
            cache,
            settings,
            spec,
            validate=index < settings["decode_validation_spans"],
          )
          if (
            condition.requested_ms
            and condition.requested_ms == settings["normalization_control_ms"]
          ):
            by_name[condition.name + "+target_stats"] = _analyze_condition(
              condition,
              target,
              base,
              cache,
              settings,
              spec,
              validate=False,
              control=True,
            )
        original = by_name["original"]["layers"]["final"]["scores"]["target_frames"]
        if predictions is not None:
          archived = predictions[key]
          if (
            archived.get("audio_sha256"),
            archived.get("raw_predicted_phones"),
            archived.get("processed_ipa"),
          ) != (
            spans[key].audio_sha256,
            original["raw_prediction"],
            original["processed_prediction"],
          ) or archived.get("error") is not None:
            raise ValueError("Original decode differs from the archived prediction")
        row = {
          "utt_id": key,
          "audio_sha256": spans[key].audio_sha256,
          "parent_utt_id": lineage[key]["parent_utt_id"],
          "recording_id": spans[key].recording_id,
          "language": spans[key].language,
          "duration_sec": spans[key].duration_sec,
          "parent_sha256": lineage[key]["parent_audio_sha256"],
          "source_recording_sha256": lineage[key]["source_recording_sha256"],
          "parent_target_samples": [target.start, target.stop],
          "recording_target_samples": [
            target.source_start + target.start,
            target.source_start + target.stop,
          ],
          "native_sample_rate": target.native_rate,
          "native_pcm16_max_abs_error": target.quantization_error,
          "original_status": "raw_empty"
          if original["raw_empty"]
          else (
            "postprocessing_empty" if original["postprocessing_empty"] else "nonempty"
          ),
          "pilot_member": key in pilot,
          "conditions": by_name,
        }
        atomic_write_json(shard, row)
        run_rows.append(_compact_for_summary(row))
        validated += sum(c["upstream_transcription_verified"] for c in by_name.values())
        _event(
          output,
          "span_completed",
          utt_id=key,
          position=index + 1,
          total=len(membership),
        )
      except Exception as exc:
        _event(output, "span_failed", utt_id=key, position=index + 1, error=str(exc))
        raise RuntimeError(f"Context diagnostic failed on {key}: {exc}") from exc
    if not validated:
      raise RuntimeError("No upstream decoding equivalence checks were recorded")
    label = "balanced_pilot" if cohort == "pilot" else "population"
    if smoke_limit is not None:
      label += "_smoke"
    cohorts = {label: context_reporting.summarize(run_rows, settings)}
    if cohort == "population" and (
      pilot_rows := [row for row in run_rows if row["pilot_member"]]
    ):
      name = (
        "balanced_pilot" if len(pilot_rows) == len(pilot) else "balanced_pilot_subset"
      )
      cohorts[name] = context_reporting.summarize(pilot_rows, settings)
    report = {
      **identity,
      "exploratory": True,
      "upstream_validated_condition_rows": validated,
      "pilot_membership_spans": len(pilot),
      "cohorts": cohorts,
      "inference_this_invocation": {
        "forward_calls": cache.forward_calls,
        "disk_hits": cache.disk_hits,
        "memory_hits": cache.memory_hits,
      },
    }
    for name, summary in cohorts.items():
      context_reporting.figures(name, summary, output, settings["extensions_ms"])
    atomic_write_json(output / "report.json", report)
    _event(
      output, "run_completed", spans=len(membership), forward_calls=cache.forward_calls
    )
    return report


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  for name in (
    "spans",
    "lineage",
    "frozen-parent",
    "partial-parent",
    "pilot-membership",
  ):
    parser.add_argument(f"--{name}", type=Path, required=True)
  parser.add_argument("--original-predictions", type=Path)
  parser.add_argument("--config", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--cohort", choices=("pilot", "population"), default="pilot")
  parser.add_argument("--device", choices=("cpu", "cuda", "auto"))
  parser.add_argument("--smoke-limit", type=int)
  parser.add_argument("--resume", action="store_true")
  parser.add_argument("--verify-inputs-only", action="store_true")
  args = parser.parse_args()
  config = load_toml(args.config)
  if args.device:
    config["device"]["type"] = args.device
  inputs = Inputs(**{name: getattr(args, name) for name in Inputs.__dataclass_fields__})
  result = run(
    inputs,
    config,
    args.output,
    cohort=args.cohort,
    resume=args.resume,
    smoke_limit=args.smoke_limit,
    verify_inputs_only=args.verify_inputs_only,
  )
  if args.verify_inputs_only:
    print(json.dumps(result, indent=2))
  else:
    print(args.output / "report.json")


if __name__ == "__main__":
  main()
