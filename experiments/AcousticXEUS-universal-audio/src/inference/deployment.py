"""Pack, transcribe, batch, resume, and compare AcousticXEUS recognizers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import OrderedDict
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from scipy.special import softmax

from src.artifacts import atomic_write_json, atomic_write_text, sha256_json
from src.audio import AudioData, load_audio
from src.config import file_sha256, load_toml
from src.diagnostics.ctc_context import greedy_runs
from src.evaluation.alignment import align_phones
from src.evaluation.metrics import token_metrics
from src.inference.execution import (
  EXIT_LAYER,
  configure_residency,
  observe_fixed,
  resolve_execution,
)
from src.models.phoneticxeus import (
  MODEL_ID,
  MODEL_REVISION,
  PhoneticXEUSRecognizer,
)
from src.phase3.calibration import Calibration, calibrate_logits
from src.phase3.decoding import greedy_decode, prefix_beam_decode
from src.phase3.experiments import Experiment, named_experiments
from src.phase3b.experiments import select_experiments
from src.phase3b.model import Phase3BModel
from src.phase3b.references import fused_frame_log_probabilities
from src.phase3b.targets import ArticulatorySchema
from src.phase3b.training import save_checkpoint
from src.phase3c.acoustic import Config as AcousticConfig
from src.phase3c.inference import alternative_candidates, phone_times, recognize
from src.phase3c.inference import load_bundle as load_phase3c_bundle

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a"}
BUNDLE_SCHEMA = "acousticxeus-deployment-v1"


@dataclass(frozen=True)
class InputRecord:
  recording_id: str
  path: Path
  source: dict[str, Any]


@dataclass(frozen=True)
class Chunk:
  index: int
  start_sec: float
  end_sec: float
  owner_start_sec: float
  owner_end_sec: float


def _json(path: Path) -> dict[str, Any]:
  return json.loads(path.read_text(encoding="utf-8"))


def _safe_id(value: str) -> str:
  return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


def discover_inputs(path: str | Path, *, recursive: bool = False) -> list[InputRecord]:
  """Resolve one audio file, a directory, or a JSONL manifest deterministically."""
  source = Path(path).expanduser()
  if source.is_file() and source.suffix.lower() in AUDIO_EXTENSIONS:
    return [InputRecord(source.stem, source.resolve(), {"input_kind": "file"})]
  if source.is_dir():
    iterator = source.rglob("*") if recursive else source.glob("*")
    files = sorted(
      item.resolve()
      for item in iterator
      if item.is_file() and item.suffix.lower() in AUDIO_EXTENSIONS
    )
    identifiers = [str(item.relative_to(source.resolve())) for item in files]
    return [
      InputRecord(identifier, item, {"input_kind": "directory"})
      for identifier, item in zip(identifiers, files, strict=True)
    ]
  if source.is_file() and source.suffix.lower() in {".jsonl", ".json"}:
    records = []
    seen = set()
    for line_number, line in enumerate(
      source.read_text(encoding="utf-8").splitlines(), 1
    ):
      if not line.strip():
        continue
      row = json.loads(line)
      raw_path = row.get("audio_path") or row.get("path")
      identifier = str(row.get("recording_id") or row.get("utt_id") or "")
      if not raw_path or not identifier or identifier in seen:
        raise ValueError(
          f"{source}:{line_number}: requires unique recording_id/utt_id and audio_path"
        )
      audio = Path(raw_path).expanduser()
      if not audio.is_absolute():
        audio = source.parent / audio
      if audio.suffix.lower() not in AUDIO_EXTENSIONS:
        raise ValueError(f"{source}:{line_number}: unsupported audio extension")
      seen.add(identifier)
      records.append(
        InputRecord(
          identifier,
          audio.resolve(),
          {"input_kind": "manifest", "manifest_row": row},
        )
      )
    return records
  raise ValueError(f"Input is not supported audio, a directory, or JSONL: {source}")


def plan_chunks(
  duration_sec: float,
  *,
  maximum_sec: float,
  context_sec: float = 1.0,
  overlap_sec: float = 0.0,
) -> list[Chunk]:
  """Create bounded inference windows and non-overlapping midpoint ownership."""
  if maximum_sec <= 0 or context_sec < 0 or overlap_sec < 0:
    raise ValueError("Chunk durations must be finite and nonnegative")
  core = maximum_sec - 2 * context_sec
  if duration_sec <= maximum_sec:
    return [Chunk(0, 0.0, duration_sec, 0.0, duration_sec)]
  if core <= 0 or overlap_sec >= core:
    raise ValueError("maximum_sec must exceed 2*context_sec and core overlap")
  step = core - overlap_sec
  starts = []
  cursor = 0.0
  while cursor < duration_sec:
    starts.append(cursor)
    if cursor + core >= duration_sec:
      break
    cursor += step
  cores = [(start, min(duration_sec, start + core)) for start in starts]
  chunks = []
  for index, (left, right) in enumerate(cores):
    owner_left = 0.0 if index == 0 else (left + cores[index - 1][1]) / 2
    owner_right = (
      duration_sec if index + 1 == len(cores) else (right + cores[index + 1][0]) / 2
    )
    chunks.append(
      Chunk(
        index,
        max(0.0, left - context_sec),
        min(duration_sec, right + context_sec),
        owner_left,
        owner_right,
      )
    )
  return chunks


def pack_phase3b(
  run: str | Path,
  experiment: str,
  output: str | Path,
  config_path: str | Path,
  *,
  a7: dict[str, Any] | None = None,
) -> None:
  """Create a self-describing inference bundle from a selected Phase 3B run."""
  root = Path(run)
  config = load_toml(config_path)
  selected = _json(root / "select.json")["experiments"].get(experiment)
  if not selected or selected.get("status") != "trained":
    raise ValueError(f"{experiment} is not a trained selected experiment")
  checkpoint = Path(selected["checkpoint"])
  if not checkpoint.is_file():
    checkpoint = root / experiment / "checkpoints" / checkpoint.name
  payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
  estimate = _json(root / "estimate.json")
  calibration = _json(root / "calibrate.json")["experiments"][experiment]["selected"]
  spec = select_experiments([experiment], config.get("ablations"))[experiment]
  architecture = config["architecture"]
  if spec.residual_base == "A7" and a7 is None:
    raise ValueError("A7 residual bundles require --phase3a-experiment-json")
  metadata = {
    **payload["metadata"],
    "neural_constructor": {
      "fusion_method": spec.fusion_method,
      "dropout": float(architecture.get("dropout", 0.1)),
      "temporal_kernel_size": architecture.get("temporal_kernel_size"),
    },
  }
  context = {
    "schema": BUNDLE_SCHEMA,
    "kind": "phase3b",
    "experiment": experiment,
    "synthetic": estimate.get("checkpoint_sha256") is None,
    "checkpoint_sha256": estimate.get("checkpoint_sha256"),
    "model_revision": MODEL_REVISION,
    "fixed_exit_candidate": (
      EXIT_LAYER
      if tuple(metadata["input_dims"]) == ("12",)
      and metadata["head_strategy"] == "replacement"
      and a7 is None
      else None
    ),
    "decoder": calibration,
    "a7": a7,
    "source": {
      "run": str(root.resolve()),
      "checkpoint": str(checkpoint),
      "checkpoint_sha256": file_sha256(checkpoint),
      "checkpoint_bytes": checkpoint.stat().st_size,
      "config": str(Path(config_path).resolve()),
      "config_sha256": file_sha256(config_path),
    },
  }
  context["configuration_sha256"] = sha256_json(
    [metadata, calibration, a7, payload["vocabulary"], payload["blank_id"]]
  )
  save_checkpoint(
    output,
    {
      "context": context,
      "model": payload["model"],
      "metadata": metadata,
      "vocabulary": payload["vocabulary"],
      "blank_id": payload["blank_id"],
    },
  )


def pack_phase3a(artifact: str | Path, experiment: str, output: str | Path) -> None:
  """Pack a static Phase 3A decoder/fusion experiment without model weights."""
  value = _json(Path(artifact))
  candidates = {**value.get("matrix", {}), **value.get("selected", {})}
  if experiment in candidates:
    row = candidates[experiment].get("experiment", candidates[experiment])
    selected = Experiment.from_dict(row)
  elif experiment in named_experiments():
    selected = named_experiments()[experiment]
  else:
    raise ValueError(f"Phase 3A artifact does not contain {experiment}")
  save_checkpoint(
    output,
    {
      "context": {
        "schema": BUNDLE_SCHEMA,
        "kind": "phase3a",
        "experiment": experiment,
        "checkpoint_sha256": None,
        "synthetic": False,
        "a7": asdict(selected),
        "decoder": {
          "decoder": selected.decoder,
          "beam_width": selected.beam_width,
          "token_prune": selected.token_prune,
        },
        "source": {
          "artifact": str(Path(artifact).resolve()),
          "artifact_sha256": file_sha256(artifact),
        },
      }
    },
  )


def _phase3b_model(bundle: dict[str, Any], device: str) -> Phase3BModel:
  metadata = bundle["metadata"]
  model = Phase3BModel(
    metadata["input_dims"],
    metadata["projection_dim"],
    len(bundle["vocabulary"]),
    articulatory_schema=ArticulatorySchema.from_dict(metadata["articulatory_schema"]),
    boundary=metadata["boundary"],
    head_strategy=metadata["head_strategy"],
    residual_scale=metadata["residual_scale"],
    **metadata["neural_constructor"],
  )
  model.load_state_dict(bundle["model"], strict=True)
  return model.to(device).eval()


class Runner:
  """A loaded model and its immutable deployment context."""

  def __init__(
    self,
    specification: str,
    device: str,
    cache_dir: str | None,
    *,
    recognizer=None,
    observe=None,
    execution_mode="full",
    exit_layer=None,
    validation=None,
    revalidate_checkpoint=False,
    decoder_mode="frozen",
    resident_model_reduction=False,
    resident_validation=None,
    _validation_run=False,
  ):
    self.device = device
    self.path = None if specification == "original" else Path(specification)
    self.bundle: dict[str, Any] = {}
    self.model = None
    if self.path is None:
      self.context = {
        "schema": BUNDLE_SCHEMA,
        "kind": "original",
        "experiment": "PhoneticXEUS",
        "decoder": {},
        "a7": None,
      }
      self.fingerprint = sha256_json(self.context)
    else:
      self.fingerprint = file_sha256(self.path)
      probe = torch.load(self.path, map_location="cpu", weights_only=True)
      self.context = probe["context"]
      if self.context.get("schema") not in {None, BUNDLE_SCHEMA}:
        raise ValueError("Unknown deployment bundle schema")
      kind = self.context.get("kind", "phase3c")
      configuration = self.context.get("configuration_sha256")
      if (
        kind == "phase3b"
        and configuration is not None
        and configuration
        != (
          sha256_json(
            [
              probe["metadata"],
              self.context["decoder"],
              self.context["a7"],
              probe["vocabulary"],
              probe["blank_id"],
            ]
          )
        )
      ):
        raise ValueError("Bundle deployment configuration does not match its identity")
      if kind == "phase3c":
        self.bundle, self.model = load_phase3c_bundle(self.path, device)
      elif kind == "phase3b":
        self.bundle = probe
        self.model = _phase3b_model(probe, device)
      elif kind == "phase3a":
        self.bundle = probe
      else:
        raise ValueError(f"Unknown deployment bundle kind: {kind}")
    if self.context.get("synthetic"):
      raise ValueError("Synthetic experiment bundles cannot transcribe real audio")
    if self.context.get("model_revision", MODEL_REVISION) != MODEL_REVISION:
      raise ValueError("Bundle model revision differs from the pinned recognizer")
    if decoder_mode not in {"greedy", "frozen"}:
      raise ValueError(f"Unknown decoder mode: {decoder_mode}")
    self.decoder_mode = decoder_mode
    self.recognizer = recognizer or PhoneticXEUSRecognizer.load(
      device=device, cache_dir=cache_dir, local_files_only=True
    )
    self.observe = observe
    if getattr(self.recognizer, "_fixed_only", False):
      raise ValueError("A recognizer with relocated layers cannot be shared")
    self.checkpoint = (
      self.recognizer.revalidate_checkpoint()
      if revalidate_checkpoint
      else self.recognizer.verify_checkpoint()
    )
    expected = self.context.get("checkpoint_sha256")
    if expected is not None and self.checkpoint != expected:
      raise ValueError("Bundle backbone hash differs from the pinned recognizer")
    if self.bundle and "vocabulary" in self.bundle:
      spec = self.recognizer.ctc_diagnostic_spec()
      if (
        list(self.recognizer.vocabulary) != self.bundle["vocabulary"]
        or spec["blank_id"] != self.bundle["blank_id"]
      ):
        raise ValueError("Bundle vocabulary or blank token is incompatible")
    self.recognizer._model.requires_grad_(False).eval()
    self.execution = resolve_execution(
      self, execution_mode, exit_layer, validation, _validation_run
    )
    self.execution["resident_model_reduction"] = configure_residency(
      self,
      resident_model_reduction,
      resident_validation,
      _validation_run,
      shared=recognizer is not None,
    )

  @property
  def decoder_settings(self):
    return {} if self.decoder_mode == "greedy" else self.context.get("decoder", {})

  def _reference(self, samples: np.ndarray, diagnostics: bool) -> dict[str, Any]:
    experiment = (
      Experiment.from_dict(self.context["a7"])
      if self.context.get("a7")
      else named_experiments()["A0"]
    )
    observe = self.observe or self.recognizer.phase3_ctc_output
    result = observe(samples, representations=(), heads=experiment.heads)
    logits = (
      fused_frame_log_probabilities(
        result.logits, result.valid_mask, experiment, result.blank_id
      )
      if len(experiment.heads) > 1 or experiment.heads != ("final",)
      else result.logits["final"]
    )
    decoder = self.decoder_settings
    logits = calibrate_logits(
      logits,
      result.blank_id,
      Calibration(
        blank_bias=decoder.get("blank_bias", 0),
        temperature=decoder.get("temperature", 1),
      ),
    )
    valid_logits = logits[result.valid_mask]
    times = result.frame_timestamps_sec[result.valid_mask]
    stride = result.stride_samples / result.sample_rate
    if decoder.get("decoder") == "beam":
      decoded = prefix_beam_decode(
        valid_logits,
        result.vocabulary,
        result.blank_id,
        beam_width=decoder.get("beam_width", 10),
        token_prune=decoder.get("token_prune"),
      )
      emissions = phone_times(
        valid_logits,
        decoded.token_ids,
        result.vocabulary,
        result.blank_id,
        times,
        stride,
        len(samples) / result.sample_rate,
      )
    else:
      decoded = greedy_decode(valid_logits, result.vocabulary, result.blank_id)
      emissions = greedy_runs(
        np.asarray(decoded.frame_token_ids, dtype=int),
        times,
        result.vocabulary,
        result.blank_id,
        stride,
        len(samples) / result.sample_rate,
      )
    probabilities = (
      softmax(valid_logits, axis=-1) if len(valid_logits) else valid_logits
    )
    intervals = []
    for event in emissions:
      covered = (times >= event.start_sec) & (times <= event.end_sec)
      token = result.vocabulary.index(event.token)
      mean = probabilities[covered].mean(axis=0) if covered.any() else None
      intervals.append(
        {
          **asdict(event),
          "confidence": float(probabilities[covered, token].mean())
          if covered.any()
          else None,
          "confidence_type": "ctc_posterior_not_calibrated_correctness",
          "interval_type": "estimated_ctc_alignment",
          "alternative_candidates": alternative_candidates(
            mean, result.vocabulary, result.blank_id, token
          ),
        }
      )
    report = {
      "ipa": decoded.processed_ipa,
      "phones": list(decoded.tokens),
      "emissions": intervals,
      "decoder": decoder.get("decoder", "greedy"),
      "valid_frames": int(result.valid_mask.sum()),
      "duration_sec": len(samples) / result.sample_rate,
    }
    if diagnostics:
      report["frames"] = {
        "times_sec": result.frame_timestamps_sec.tolist(),
        "valid": result.valid_mask.tolist(),
        "logits_valid_frames": valid_logits.tolist(),
      }
    return report

  def window(
    self,
    samples: np.ndarray,
    original: dict[str, Any],
    diagnostics: bool,
    *,
    trace=None,
  ):
    if self.recognizer.verified_checkpoint_sha256 != self.checkpoint:
      raise RuntimeError("The verified backbone identity changed after initialization")
    kind = self.context.get("kind", "phase3c")
    if kind in {"original", "phase3a"}:
      return self._reference(samples, diagnostics)
    fixed = self.execution["effective_mode"] == "fixed"
    observe = self.observe
    if fixed:
      observe = (
        self.observe.fixed
        if isinstance(self.observe, SharedObservationCache)
        else lambda samples, **options: observe_fixed(
          self.recognizer, samples, **options
        )
      )
    return recognize(
      samples,
      self.recognizer,
      self.model,
      config=AcousticConfig(**self.context.get("acoustic_config", {})),
      alignment=self.context.get("alignment", "linear"),
      stats=self.context.get("normalization", {}),
      device=self.device,
      decoder=self.decoder_settings,
      a7=Experiment.from_dict(self.context["a7"]) if self.context.get("a7") else None,
      diagnostics=diagnostics,
      original=original,
      observe=observe,
      representation_only=fixed,
      trace=trace,
    )


class SharedObservationCache:
  """Reuse observations from one pinned FP32 recognizer within each path."""

  def __init__(self, recognizer, maximum_entries: int = 2):
    if maximum_entries < 1:
      raise ValueError("Shared observation cache must retain at least one entry")
    self.recognizer = recognizer
    self.maximum_entries = maximum_entries
    self.values = OrderedDict()

  def __call__(self, samples, **_options):
    return self._get(
      samples,
      "full",
      self.recognizer.phase3_ctc_output,
      {
        "representations": ("frontend", "4", "8", "12", "final"),
        "heads": ("4", "8", "12", "final"),
      },
    )

  def fixed(self, samples, *, representations, heads):
    if tuple(representations) != ("12",) or heads:
      raise ValueError("Fixed cache only supports the layer-12 representation")
    return self._get(
      samples,
      "fixed-12",
      lambda array, **options: observe_fixed(self.recognizer, array, **options),
      {"representations": ("12",), "heads": ()},
    )

  def _get(self, samples, path, observe, options):
    array = np.ascontiguousarray(samples, dtype=np.float32)
    key = (path, hashlib.sha256(array.view(np.uint8)).hexdigest())
    if key in self.values:
      self.values.move_to_end(key)
      return self.values[key]
    result = observe(array, **options)
    self.values[key] = result
    while len(self.values) > self.maximum_entries:
      self.values.popitem(last=False)
    return result


def _preprocess(audio: AudioData, normalize: bool) -> tuple[np.ndarray, dict[str, Any]]:
  samples = audio.samples
  details = {
    "mono": True,
    "target_sample_rate": audio.sample_rate,
    "normalization": None,
  }
  if normalize:
    peak = float(np.max(np.abs(samples)))
    if peak > 0:
      samples = np.ascontiguousarray(samples / peak, dtype=np.float32)
    details["normalization"] = {"method": "peak", "input_peak": peak}
  return samples, details


def transcribe_record(
  runner: Runner,
  record: InputRecord,
  *,
  maximum_chunk_sec: float,
  context_sec: float,
  overlap_sec: float,
  normalize: bool,
  diagnostics: bool,
  traces: list | None = None,
  profile: dict | None = None,
) -> dict[str, Any]:
  started = perf_counter()
  audio = load_audio(record.path)
  loaded = perf_counter()
  samples, preprocessing = _preprocess(audio, normalize)
  preprocessed = perf_counter()
  chunks = plan_chunks(
    len(samples) / audio.sample_rate,
    maximum_sec=maximum_chunk_sec,
    context_sec=context_sec,
    overlap_sec=overlap_sec,
  )
  original = {
    "sample_rate": audio.original_sample_rate,
    "frames": audio.original_frames,
    "channels": audio.original_channels,
  }
  emissions = []
  diagnostics_rows = []
  window_seconds = 0.0
  for chunk in chunks:
    first, last = (
      round(chunk.start_sec * audio.sample_rate),
      round(chunk.end_sec * audio.sample_rate),
    )
    trace = {} if traces is not None else None
    window_start = perf_counter()
    report = runner.window(
      samples[first:last],
      original,
      diagnostics,
      **({"trace": trace} if trace is not None else {}),
    )
    window_seconds += perf_counter() - window_start
    if traces is not None:
      traces.append(trace)
    if profile is not None:
      for key, value in report.get("timing", {}).items():
        profile[key] = profile.get(key, 0.0) + value
    kept = 0
    for event in report["emissions"]:
      shifted = {
        **event,
        "start_sec": event["start_sec"] + chunk.start_sec,
        "end_sec": event["end_sec"] + chunk.start_sec,
        "chunk_index": chunk.index,
      }
      midpoint = (shifted["start_sec"] + shifted["end_sec"]) / 2
      is_last = chunk.index + 1 == len(chunks)
      if chunk.owner_start_sec <= midpoint < chunk.owner_end_sec or (
        is_last and midpoint <= chunk.owner_end_sec
      ):
        emissions.append(shifted)
        kept += 1
    diagnostics_rows.append(
      {
        "index": chunk.index,
        "input_start_sec": chunk.start_sec,
        "input_end_sec": chunk.end_sec,
        "ownership_start_sec": chunk.owner_start_sec,
        "ownership_end_sec": chunk.owner_end_sec,
        "valid_frames": report["valid_frames"],
        "emissions_kept": kept,
        "decoder": report["decoder"],
      }
    )
  phones = [event["token"] for event in emissions]
  previous_start = 0.0
  for event in emissions:
    event["start_sec"] = min(
      audio.duration_sec, max(previous_start, float(event["start_sec"]))
    )
    event["end_sec"] = min(
      audio.duration_sec, max(event["start_sec"], float(event["end_sec"]))
    )
    previous_start = event["start_sec"]
  ipa = "".join(
    token for token in phones if not (token.startswith("<") and token.endswith(">"))
  ).strip()
  assembled = perf_counter()
  result = {
    "schema": "acousticxeus-transcription-v1",
    "recording_id": record.recording_id,
    "source_path": str(record.path),
    "source": record.source,
    "source_audio": {
      "sha256": file_sha256(record.path),
      "original_sample_rate": audio.original_sample_rate,
      "original_channels": audio.original_channels,
      "original_frames": audio.original_frames,
      "duration_sec": audio.duration_sec,
      "retained": True,
    },
    "ipa": ipa,
    "phones": phones,
    "phone_intervals": emissions,
    "boundaries": "estimated_ctc_alignment_not_externally_validated",
    "confidence": "ctc_posterior_not_calibrated_correctness_probability",
    "chunks": diagnostics_rows,
    "model": {
      "kind": runner.context.get("kind", "phase3c"),
      "experiment": runner.context.get("experiment"),
      "bundle": str(runner.path) if runner.path else None,
      "bundle_sha256": runner.fingerprint,
      "upstream_model_id": MODEL_ID,
      "upstream_revision": MODEL_REVISION,
      "checkpoint_sha256": (
        runner.checkpoint
        if hasattr(runner, "checkpoint")
        else runner.recognizer.verify_checkpoint()
      ),
      **getattr(runner.recognizer, "snapshot_configuration", {}),
      **(
        {"source": runner.context.get("source", {})}
        if hasattr(runner, "execution")
        else {}
      ),
    },
    "preprocessing": preprocessing,
    "decoder": getattr(runner, "decoder_settings", runner.context.get("decoder", {})),
    "runtime": {
      "device": runner.device,
    },
    "warnings": (
      [
        "Long audio used midpoint-owned token stitching; independently "
        "normalized chunk logits are not claimed equivalent to one full forward."
      ]
      if len(chunks) > 1
      else []
    ),
    "error": None,
  }
  if diagnostics:
    result["diagnostics_enabled"] = True
  if hasattr(runner, "execution"):
    result["execution"] = runner.execution
  elapsed = perf_counter() - started
  result["runtime"].update(
    seconds=elapsed,
    real_time_factor=elapsed / audio.duration_sec if audio.duration_sec else None,
  )
  if profile is not None:
    profile.update(
      audio_loading_and_resampling_seconds=loaded - started,
      waveform_preprocessing_seconds=preprocessed - loaded,
      chunk_planning_and_stitching_seconds=assembled - preprocessed - window_seconds,
      metadata_seconds=perf_counter() - assembled,
    )
  return result


def _textgrid(result: dict[str, Any]) -> str:
  duration = result["source_audio"]["duration_sec"]
  intervals = result["phone_intervals"]
  lines = [
    'File type = "ooTextFile"',
    'Object class = "TextGrid"',
    "",
    "xmin = 0",
    f"xmax = {duration:.9f}",
    "tiers? <exists>",
    "size = 1",
    "item []:",
    "    item [1]:",
    '        class = "IntervalTier"',
    '        name = "estimated_phones"',
    "        xmin = 0",
    f"        xmax = {duration:.9f}",
    f"        intervals: size = {len(intervals)}",
  ]
  for index, event in enumerate(intervals, 1):
    token = event["token"].replace('"', '""')
    lines.extend(
      [
        f"        intervals [{index}]:",
        f"            xmin = {event['start_sec']:.9f}",
        f"            xmax = {event['end_sec']:.9f}",
        f'            text = "{token}"',
      ]
    )
  return "\n".join(lines) + "\n"


def export_results(path: str | Path, rows: list[dict[str, Any]], format_: str) -> None:
  destination = Path(path)
  if format_ == "json":
    atomic_write_json(destination, rows[0] if len(rows) == 1 else rows)
  elif format_ == "jsonl":
    atomic_write_text(
      destination,
      "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
    )
  elif format_ == "txt":
    atomic_write_text(
      destination,
      "".join(f"{row['recording_id']}\t{row.get('ipa', '')}\n" for row in rows),
    )
  elif format_ == "csv":
    stream = io.StringIO()
    writer = csv.DictWriter(
      stream,
      fieldnames=("recording_id", "source_path", "ipa", "phones", "runtime", "error"),
    )
    writer.writeheader()
    for row in rows:
      writer.writerow(
        {
          "recording_id": row["recording_id"],
          "source_path": row["source_path"],
          "ipa": row.get("ipa"),
          "phones": json.dumps(row.get("phones"), ensure_ascii=False),
          "runtime": json.dumps(row.get("runtime")),
          "error": row.get("error"),
        }
      )
    atomic_write_text(destination, stream.getvalue())
  else:
    raise ValueError(f"Unknown output format: {format_}")


def compare_results(models: dict[str, dict[str, Any]]) -> dict[str, Any]:
  comparisons = []
  low_confidence = {
    name: [
      {
        "start_sec": event["start_sec"],
        "end_sec": event["end_sec"],
        "phone": event["token"],
        "confidence": event.get("confidence"),
      }
      for event in result.get("phone_intervals", [])
      if event.get("confidence") is not None and event["confidence"] < 0.5
    ]
    for name, result in sorted(models.items())
  }
  for left, right in combinations(sorted(models), 2):
    first, second = models[left], models[right]
    metrics = token_metrics(first["phones"], second["phones"])
    steps = align_phones(first["phones"], second["phones"])
    review = []
    for step in steps:
      if step.operation == "match":
        continue
      intervals = []
      first_intervals = first.get("phone_intervals", [])
      second_intervals = second.get("phone_intervals", [])
      if step.reference_index is not None and step.reference_index < len(
        first_intervals
      ):
        intervals.append(first_intervals[step.reference_index])
      if step.predicted_index is not None and step.predicted_index < len(
        second_intervals
      ):
        intervals.append(second_intervals[step.predicted_index])
      review.append(
        {
          **step.to_dict(),
          "start_sec": min((item["start_sec"] for item in intervals), default=None),
          "end_sec": max((item["end_sec"] for item in intervals), default=None),
          "annotation_status": "manual_review_required",
        }
      )
    comparisons.append(
      {
        "left": left,
        "right": right,
        "phone_edit_distance": metrics["errors"],
        "feature_edit_distance": metrics["fed"],
        "unsupported_feature_tokens": metrics["unsupported_ipa"],
        "alignment": [step.to_dict() for step in steps],
        "disagreement_regions": review,
        "manual_annotation_export": review,
        "warning": "Agreement is not evidence of correctness.",
      }
    )
  return {
    "models": models,
    "pairwise": comparisons,
    "low_confidence_threshold": 0.5,
    "low_confidence_regions": low_confidence,
  }


def _transcription_options(parser: argparse.ArgumentParser) -> None:
  parser.add_argument("--settings", help="Deployment TOML; CLI values override it")
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--cache-dir")
  parser.add_argument("--maximum-chunk-sec", type=float)
  parser.add_argument("--context-sec", type=float)
  parser.add_argument("--overlap-sec", type=float)
  parser.add_argument("--normalize", action="store_true", default=None)
  parser.add_argument("--diagnostics", action="store_true")
  parser.add_argument("--execution-mode", choices=("full", "fixed", "auto"))
  parser.add_argument("--exit-layer", type=int)
  parser.add_argument("--validation", help="Matching end-to-end equivalence.json")
  parser.add_argument("--revalidate-checkpoint", action="store_true")
  parser.add_argument("--decoder-mode", choices=("greedy", "frozen"))
  parser.add_argument("--resident-model-reduction", action="store_true", default=None)
  parser.add_argument("--resident-validation")


def _resolve_options(args) -> None:
  defaults = {
    "maximum_chunk_sec": 30.0,
    "context_sec": 1.0,
    "overlap_sec": 0.5,
    "normalize": False,
    "execution_mode": "full",
    "exit_layer": None,
    "validation": None,
    "decoder_mode": "frozen",
    "resident_model_reduction": False,
    "resident_validation": None,
  }
  configured = load_toml(args.settings).get("inference", {}) if args.settings else {}
  for name, default in defaults.items():
    if getattr(args, name) is None:
      setattr(args, name, configured.get(name, default))


def _one(runner, record, args):
  return transcribe_record(
    runner,
    record,
    maximum_chunk_sec=args.maximum_chunk_sec,
    context_sec=args.context_sec,
    overlap_sec=args.overlap_sec,
    normalize=args.normalize,
    diagnostics=args.diagnostics,
  )


def _runner(args, specification, **shared):
  return Runner(
    specification,
    args.device,
    args.cache_dir,
    execution_mode=args.execution_mode,
    exit_layer=args.exit_layer,
    validation=args.validation,
    decoder_mode=args.decoder_mode,
    resident_model_reduction=args.resident_model_reduction,
    resident_validation=args.resident_validation,
    revalidate_checkpoint=args.revalidate_checkpoint
    and shared.get("recognizer") is None,
    **shared,
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  packer = commands.add_parser("pack")
  packer.add_argument("--run")
  packer.add_argument("--experiment", required=True)
  packer.add_argument("--config", default="configs/phase3b/workflow.toml")
  packer.add_argument("--phase3a-artifact")
  packer.add_argument("--phase3a-experiment-json")
  packer.add_argument("--output", required=True)
  single = commands.add_parser("transcribe")
  single.add_argument("--model", required=True, help="Bundle path or 'original'")
  single.add_argument("--input", required=True)
  single.add_argument("--output")
  single.add_argument(
    "--format", choices=("json", "jsonl", "csv", "txt"), default="json"
  )
  single.add_argument("--textgrid")
  _transcription_options(single)
  batch = commands.add_parser("batch")
  batch.add_argument("--model", required=True)
  batch.add_argument("--input", required=True)
  batch.add_argument("--output", required=True)
  batch.add_argument(
    "--format", choices=("json", "jsonl", "csv", "txt"), default="jsonl"
  )
  batch.add_argument("--recursive", action="store_true")
  batch.add_argument("--no-resume", action="store_true")
  _transcription_options(batch)
  comparison = commands.add_parser("compare")
  comparison.add_argument(
    "--model",
    action="append",
    required=True,
    help="NAME=BUNDLE or NAME=original",
  )
  comparison.add_argument("--input", required=True)
  comparison.add_argument("--output", required=True)
  comparison.add_argument("--observation-cache-entries", type=int, default=2)
  _transcription_options(comparison)
  args = parser.parse_args()

  if args.command == "pack":
    if args.phase3a_artifact:
      pack_phase3a(args.phase3a_artifact, args.experiment, args.output)
    else:
      if not args.run:
        parser.error("pack requires --run unless --phase3a-artifact is used")
      a7 = (
        _json(Path(args.phase3a_experiment_json))
        if args.phase3a_experiment_json
        else None
      )
      if (Path(args.run) / "deployment.json").is_file():
        from src.phase3c.inference import pack

        pack(args.run, args.experiment, args.output)
        bundle = torch.load(args.output, map_location="cpu", weights_only=True)
        bundle["context"].update(
          schema=BUNDLE_SCHEMA, kind="phase3c", experiment=args.experiment
        )
        save_checkpoint(args.output, bundle)
      else:
        pack_phase3b(args.run, args.experiment, args.output, args.config, a7=a7)
    return

  _resolve_options(args)
  records = discover_inputs(args.input, recursive=getattr(args, "recursive", False))
  if args.command == "transcribe":
    if len(records) != 1:
      raise ValueError("transcribe accepts exactly one file; use batch for collections")
    runner = _runner(args, args.model)
    result = _one(runner, records[0], args)
    if args.output:
      export_results(args.output, [result], args.format)
    else:
      print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.textgrid:
      atomic_write_text(args.textgrid, _textgrid(result))
    return

  if args.command == "compare":
    if args.resident_model_reduction:
      parser.error("Resident model reduction requires a dedicated recognizer")
    if len(records) != 1:
      raise ValueError("compare currently accepts exactly one recording")
    models = {}
    shared_recognizer = None
    shared_observe = None
    for specification in args.model:
      name, separator, bundle = specification.partition("=")
      if not separator or not name or name in models:
        raise ValueError("Each --model must be a unique NAME=BUNDLE")
      runner = _runner(
        args,
        bundle,
        recognizer=shared_recognizer,
        observe=shared_observe,
      )
      if shared_recognizer is None:
        shared_recognizer = runner.recognizer
        shared_observe = SharedObservationCache(
          shared_recognizer, args.observation_cache_entries
        )
        runner.observe = shared_observe
      models[name] = _one(runner, records[0], args)
    atomic_write_json(args.output, compare_results(models))
    return

  output = Path(args.output)
  output.mkdir(parents=True, exist_ok=True)
  runner = _runner(args, args.model)
  identity = {
    "schema": "acousticxeus-batch-v1",
    "model_fingerprint": runner.fingerprint,
    "input": str(Path(args.input).resolve()),
    "source_fingerprints": [
      {
        "recording_id": record.recording_id,
        "path": str(record.path),
        "sha256": file_sha256(record.path),
      }
      for record in records
    ],
    "settings": {
      key: getattr(args, key)
      for key in (
        "maximum_chunk_sec",
        "context_sec",
        "overlap_sec",
        "normalize",
        "diagnostics",
      )
    },
    "export_format": args.format,
  }
  if (
    args.execution_mode != "full"
    or args.decoder_mode != "frozen"
    or args.resident_model_reduction
  ):
    identity["execution"] = runner.execution
    identity["decoder_mode"] = args.decoder_mode
    identity["device"] = args.device
  receipt = output / "receipt.json"
  if receipt.is_file() and _json(receipt) != identity:
    raise ValueError("Existing output receipt does not match this model/input/config")
  if receipt.is_file() and args.no_resume:
    raise ValueError("Output exists and --no-resume was requested")
  atomic_write_json(receipt, identity)
  record_dir = output / "records"
  record_dir.mkdir(exist_ok=True)
  for index, record in enumerate(records, 1):
    target = record_dir / f"{_safe_id(record.recording_id)}.json"
    if target.is_file() and _json(target).get("error") is None:
      continue
    try:
      result = _one(runner, record, args)
    except Exception as exc:
      result = {
        "schema": "acousticxeus-transcription-v1",
        "recording_id": record.recording_id,
        "source_path": str(record.path),
        "ipa": None,
        "phones": None,
        "error": f"{type(exc).__name__}: {exc}",
      }
    atomic_write_json(target, result)
    print(f"[{index}/{len(records)}] {record.recording_id}", file=sys.stderr)
  rows = [
    _json(record_dir / f"{_safe_id(record.recording_id)}.json") for record in records
  ]
  suffix = {"json": "json", "jsonl": "jsonl", "csv": "csv", "txt": "txt"}[args.format]
  export_results(output / f"predictions.{suffix}", rows, args.format)
  failures = [row for row in rows if row.get("error")]
  export_results(output / "failures.jsonl", failures, "jsonl")


if __name__ == "__main__":
  main()
