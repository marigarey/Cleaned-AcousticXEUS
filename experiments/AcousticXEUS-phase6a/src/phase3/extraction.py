"""Offline real or synthetic extraction, with one cached forward per example."""

from __future__ import annotations

import hashlib
import json
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch

from src.artifacts import sha256_json
from src.config import file_sha256
from src.diagnostics.context_audio import to_model_audio
from src.models.phoneticxeus import (
  CHECKPOINT_SHA256,
  MODEL_REVISION,
  PhoneticXEUSRecognizer,
)
from src.profiling.stats import summarize

from .cache import CacheError, LogitCache, estimate_logit_storage
from .decoding import greedy_decode
from .experiments import Experiment, decode_experiment
from .training import infer_gate, restore_gate

MOCK_VOCABULARY = ("<blank>", "a", "t͡ʃ", "n")


def source_identity(synthetic):
  return (
    {"model": "synthetic-phase3", "revision": "1"}
    if synthetic
    else {"revision": MODEL_REVISION, "checkpoint_sha256": CHECKPOINT_SHA256}
  )


def mock_rows():
  rows = []
  for index in range(16):
    key = f"synthetic-{index}"
    duration = 0.16 + 0.02 * index
    tokens = ["a", "t͡ʃ"] if index % 2 else ["n", "a"]
    intervals = [
      {
        "kind": "known",
        "phone": phone,
        "start_sec": i * 0.06,
        "end_sec": (i + 1) * 0.06,
      }
      for i, phone in enumerate(tokens)
    ]
    intervals.append(
      {
        "kind": "unknown" if index % 3 == 0 else "unscored",
        "phone": None,
        "start_sec": 0.12,
        "end_sec": duration,
      }
    )
    rows.append(
      {
        "utt_id": key,
        "audio_path": key,
        "audio_sha256": sha256_json(key),
        "recording_id": key,
        "source_recording_sha256": sha256_json([key, "source"]),
        "decoded_pcm_fingerprint": sha256_json([key, "pcm"]),
        "speaker_reliable": False,
        "language": f"synthetic-{index % 2}",
        "source_sample_rate": 16000,
        "duration_sec": duration,
        "intervals": intervals,
        "source_kind": "protect" if index == 0 else "archive",
      }
    )
  return rows


def _audio(record):
  path = Path(record["audio_path"])
  if file_sha256(path) != record["audio_sha256"]:
    raise ValueError(f"Source audio checksum changed for {record['utt_id']}")
  with sf.SoundFile(path) as handle:
    if handle.samplerate != record["source_sample_rate"]:
      raise ValueError("Original audio sample rate differs from verified corpus")
    if "native_crop" in record:
      start, end = record["native_crop"]
      if not 0 <= start < end <= handle.frames:
        raise ValueError("Known-span crop is outside its source audio")
      handle.seek(start)
      samples = handle.read(end - start, dtype="float32", always_2d=True)
    else:
      samples = handle.read(dtype="float32", always_2d=True)
    return to_model_audio(samples, handle.samplerate)


def _mock_logits(record, heads):
  key = hashlib.sha256(record["utt_id"].encode()).digest()
  rng = np.random.default_rng(int.from_bytes(key[:8], "big"))
  frames = max(0, 1 + (round(record["duration_sec"] * 16000) - 400) // 320)
  # The mock has a fixed posterior generator, independent of references.
  logits = {}
  base = rng.normal(size=(frames, len(MOCK_VOCABULARY)))
  for index, name in enumerate(("4", "8", "12", "final")):
    if name in heads:
      values = base + rng.normal(0, 0.4, size=base.shape)
      values[:, 0] += 0.2 * index
      logits[name] = values.astype(np.float32)
  return logits, np.ones(frames, dtype=bool), (np.arange(frames) * 320 + 200) / 16000


def _cache(root, identity, settings):
  return LogitCache(
    root,
    identity=identity,
    dtype=settings.get("dtype", "float32"),
    maximum_bytes=settings.get("maximum_bytes"),
    minimum_free_bytes=settings.get("minimum_free_bytes", 0),
  )


def profile_end_to_end(records, item, *, device, config):
  """Measure actual audio-to-decode wall time on a bounded development sample."""
  if not records:
    return {"status": "disabled"}
  recognizer = PhoneticXEUSRecognizer.load(
    device=device,
    local_files_only=True,
    cache_dir=config.get("huggingface_cache"),
  )
  field = recognizer.ctc_diagnostic_spec()["receptive_field_samples"]
  experiment = Experiment.from_dict(item["experiment"])
  gate_artifact = item.get("gate")
  gate = restore_gate(gate_artifact) if gate_artifact else None
  cuda = device.startswith("cuda")
  profiles = {}
  for name in dict.fromkeys(("A0", experiment.experiment_id)):
    if cuda:
      torch.cuda.reset_peak_memory_stats(device)
    times, failures, duration, forwards = [], [], 0.0, 0
    for record in records:
      start = perf_counter()
      try:
        samples = _audio(record)
      except (ValueError, OSError, sf.LibsndfileError) as exc:
        failures.append({"utt_id": record["utt_id"], "error": str(exc)})
        continue
      if len(samples) < field:
        failures.append(
          {"utt_id": record["utt_id"], "error": "below upstream minimum input"}
        )
        continue
      if name == "A0":
        recognizer.transcribe(samples)
      else:
        output = recognizer.phase3_ctc_output(
          samples,
          heads=experiment.decode_heads,
          representations=(),
        )
        logits = output.decoder_view()
        weights = (
          infer_gate(
            gate,
            logits,
            output.blank_id,
            output.duration_sec,
            gate_artifact["smoothing_radius"],
          )
          if gate is not None
          else None
        )
        decode_experiment(
          logits,
          output.vocabulary,
          output.blank_id,
          experiment,
          duration_sec=output.duration_sec,
          trainable_weights=weights,
        )
      if cuda:
        torch.cuda.synchronize(device)
      times.append(perf_counter() - start)
      forwards += 1
      duration += record["duration_sec"]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    profiles[name] = {
      "latency": summarize(times) if times else None,
      "rtf": sum(times) / duration if duration else None,
      "peak_process_rss_bytes": peak * (1 if sys.platform == "darwin" else 1024),
      "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
      "backbone_forwards": forwards,
      "failed_examples": failures,
    }
  return {"examples": len(records), "device": device, "measurements": profiles}


def extract(records, root, settings, *, device, synthetic, config):
  heads = tuple(settings.get("heads", ("4", "8", "12", "final")))
  if (
    not heads
    or len(set(heads)) != len(heads)
    or not set(heads) <= {"4", "8", "12", "final"}
  ):
    raise ValueError("Cache heads must be a nonempty subset of 4, 8, 12, final")
  recognizer = None
  if synthetic:
    vocabulary, blank, stride, field = MOCK_VOCABULARY, 0, 320, 400
  else:
    recognizer = PhoneticXEUSRecognizer.load(
      device=device,
      local_files_only=True,
      cache_dir=config.get("huggingface_cache"),
    )
    recognizer.verify_checkpoint()
    spec = recognizer.ctc_diagnostic_spec()
    vocabulary, blank = recognizer.vocabulary, spec["blank_id"]
    stride, field = spec["stride_samples"], spec["receptive_field_samples"]
  identity = {
    "schema": "phase3-cache-v1",
    "source": source_identity(synthetic),
    "corpus_sha256": sha256_json(records),
    "heads": list(heads),
    "vocabulary": list(vocabulary),
    "blank_id": blank,
    "model_rate": 16000,
    "stride_samples": stride,
    "receptive_field_samples": field,
    "device": device,
    "extraction_code_sha256": {
      "extraction": file_sha256(__file__),
      "wrapper": file_sha256(Path(__file__).parents[1] / "models" / "phoneticxeus.py"),
    },
    "validation": {
      key: settings.get(key)
      for key in (
        "fp16_max_abs_error",
        "fp16_max_relative_error",
        "validate_upstream_examples",
      )
    },
  }
  cache = _cache(root, identity, settings)
  remaining = [record for record in records if not cache.has_valid(record["utt_id"])]
  cache._admit(
    estimate_logit_storage(
      [row["duration_sec"] for row in remaining],
      len(vocabulary),
      len(heads),
      stride / 16000,
      cache.dtype.name,
    )
  )
  failures = {}
  forward_this_run = 0
  upstream_checks = 0
  cuda = device.startswith("cuda") and not synthetic
  if cuda:
    torch.cuda.reset_peak_memory_stats(device)
  for index, record in enumerate(remaining):
    key = record["utt_id"]
    started = perf_counter()
    forward_calls = 0
    acoustic_conditions = {}
    try:
      if synthetic:
        logits, mask, times = _mock_logits(record, heads)
        forward_calls = 1
        forward_this_run += 1
        audio_seconds = 0.0
      else:
        samples = _audio(record)
        audio_seconds = perf_counter() - started
        forward_calls = 1
        forward_this_run += 1
        output = recognizer.phase3_ctc_output(
          samples,
          heads=heads,
          representations=(),
          original_sample_rate=record["source_sample_rate"],
          original_duration_sec=record["duration_sec"],
        )
        logits, mask, times = (
          output.logits,
          output.valid_mask,
          output.frame_timestamps_sec,
        )
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        silence = float(np.mean(np.abs(samples) < 0.001))
        acoustic_conditions = {
          "rms": "<0.01" if rms < 0.01 else "0.01-0.05" if rms < 0.05 else ">=0.05",
          "near_silence_fraction": "<0.5" if silence < 0.5 else ">=0.5",
        }
    except Exception as exc:
      if isinstance(exc, torch.cuda.OutOfMemoryError):
        raise
      failures[key] = {"type": type(exc).__name__, "message": str(exc)}
      continue
    extraction_seconds = perf_counter() - started
    checked = False
    if (
      recognizer is not None
      and "final" in logits
      and len(times)
      and upstream_checks < settings.get("validate_upstream_examples", 3)
    ):
      baseline = recognizer.transcribe(samples)
      decoded = greedy_decode(logits["final"], vocabulary, blank)
      if (decoded.raw_phones, decoded.processed_ipa) != (
        baseline.raw_phones,
        baseline.processed_ipa,
      ):
        raise RuntimeError("Cached A0 disagrees with upstream transcription")
      checked = True
      upstream_checks += 1
      forward_this_run += 1
    precision_error = {}
    if cache.dtype.name == "float16":
      for head, values in logits.items():
        rounded = values.astype("float16").astype("float32")
        error = float(np.max(np.abs(values - rounded), initial=0))
        if (
          not np.allclose(
            values,
            rounded,
            atol=settings.get("fp16_max_abs_error", 0.001),
            rtol=settings.get("fp16_max_relative_error", 0.001),
          )
          or greedy_decode(values, vocabulary, blank).token_ids
          != greedy_decode(rounded, vocabulary, blank).token_ids
        ):
          raise CacheError(
            f"FP16 validation failed for {key}/{head}; use an FP32 cache"
          )
        precision_error[head] = error
    cache.write(
      key,
      logits,
      valid_mask=mask,
      timestamps=times,
      metadata={
        "forward_calls": forward_calls,
        "extraction_seconds": extraction_seconds,
        "audio_loading_seconds": audio_seconds,
        "upstream_validation": checked,
        "acoustic_conditions": acoustic_conditions,
        "original_sample_rate": record["source_sample_rate"],
        "original_duration_sec": record["duration_sec"],
        "fp16_max_absolute_error_by_head": precision_error,
      },
    )
    if index % 100 == 0 or index + 1 == len(remaining):
      print(
        json.dumps(
          {
            "event": "logit_extraction",
            "processed": index + 1,
            "pending_at_start": len(remaining),
            "cache_bytes": cache.used_bytes,
            "failures": len(failures),
          }
        ),
        flush=True,
      )
  if len(failures) == len(records):
    raise RuntimeError(f"All CTC extractions failed: {next(iter(failures.values()))}")
  peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  return {
    "identity": cache.identity,
    "cache_bytes": cache.used_bytes,
    "failures": failures,
    "forward_calls_this_invocation": forward_this_run,
    "resumed_examples": len(records) - len(remaining),
    "peak_process_rss_bytes": peak * (1 if sys.platform == "darwin" else 1024),
    "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
    "estimated_dense_forward_bytes": estimate_logit_storage(
      [row["duration_sec"] for row in records],
      len(vocabulary),
      len(heads),
      stride / 16000,
      cache.dtype.name,
    ),
  }
