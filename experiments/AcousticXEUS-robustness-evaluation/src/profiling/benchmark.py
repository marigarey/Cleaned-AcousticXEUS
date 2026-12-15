"""Benchmark pinned PhoneticXEUS loading and inference."""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf

from src.audio import load_audio
from src.config import configure_caches, load_config
from src.datasets.manifest import load_manifest
from src.experiment import dependency_versions, git_commit, prepare_experiment
from src.models.phoneticxeus import MODEL_ID, MODEL_REVISION, recognizer_from_config
from src.profiling.stats import summarize


def _sync(device: str) -> None:
  if device.startswith("cuda"):
    import torch

    torch.cuda.synchronize(device)


def _measure(function: Callable[[], object], device: str) -> float:
  _sync(device)
  started = time.perf_counter()
  function()
  _sync(device)
  return time.perf_counter() - started


def _peak_rss_bytes() -> int:
  value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  return int(value if sys.platform == "darwin" else value * 1024)


def _decode_logits(
  logits: np.ndarray, vocabulary: tuple[str, ...], blank_id: int
) -> str:
  """Time the pinned upstream greedy argmax/collapse steps without a forward pass."""
  ids = np.argmax(logits, axis=-1)
  keep = np.ones(ids.shape, dtype=bool)
  keep[1:] = ids[1:] != ids[:-1]
  keep &= ids != blank_id
  tokens = [vocabulary[index] for index in ids[keep]]
  return "/".join(tokens)


def _model_components(recognizer, waveform: np.ndarray):
  """Prepare isolated frontend, conditioned encoder, CTC head, and decode calls."""
  import torch

  core = recognizer._model.model
  speech = torch.from_numpy(waveform).unsqueeze(0).to(recognizer.metadata.device)
  lengths = torch.tensor([len(waveform)], device=speech.device)

  def preprocess():
    with torch.inference_mode():
      return core._apply_preprocessing(speech, lengths)

  features, feature_lengths = preprocess()
  masks = (
    torch.arange(features.shape[1], device=features.device)[None, :]
    >= feature_lengths[:, None]
  )

  def encode():
    with torch.inference_mode():
      return core.encoder(features, feature_lengths, masks=masks, ctc=core.ctc)

  encoded, _, _ = encode()
  if isinstance(encoded, tuple):
    encoded = encoded[0]

  def head():
    with torch.inference_mode():
      return core.ctc.ctc_lo(encoded)

  logits = head()[0].detach().float().cpu().numpy()
  return preprocess, encode, head, logits


def _duration_group(duration: float | None) -> str:
  if duration is None:
    return "unknown"
  if duration < 1:
    return "under_1s"
  if duration < 3:
    return "1_to_3s"
  if duration < 8:
    return "3_to_8s"
  return "8s_and_over"


def _representative_records(manifest: str | Path, limit: int):
  """Deterministic duration/language round-robin profiling cohort."""
  groups = {}
  for record in load_manifest(manifest):
    key = (_duration_group(record.duration_sec), record.language)
    groups.setdefault(key, []).append(record)
  for records in groups.values():
    records.sort(key=lambda item: (item.recording_id or item.utt_id, item.utt_id))
  keys = sorted(groups)
  selected = []
  while len(selected) < limit and any(groups.values()):
    for key in keys:
      if groups[key] and len(selected) < limit:
        selected.append(groups[key].pop(0))
  return selected


def _real_corpus_measurements(
  recognizer, manifest: str | Path, warmups: int, repetitions: int, limit: int
) -> list[dict]:
  rows = []
  for record in _representative_records(manifest, limit):
    audio_path = Path(record.audio_path).expanduser()
    if not audio_path.is_absolute():
      audio_path = Path(manifest).parent / audio_path
    audio = load_audio(audio_path, 16_000)
    for _ in range(warmups):
      recognizer.transcribe(audio.samples)
    preprocess, encode, head, logits = _model_components(recognizer, audio.samples)
    blank_id = recognizer._model.model.get_blank_id()
    component = {
      "model_preprocessing": summarize(
        [_measure(preprocess, recognizer.metadata.device) for _ in range(repetitions)]
      ),
      "encoder": summarize(
        [_measure(encode, recognizer.metadata.device) for _ in range(repetitions)]
      ),
      "ctc_head": summarize(
        [_measure(head, recognizer.metadata.device) for _ in range(repetitions)]
      ),
      "decoding_only": summarize(
        [
          _measure(
            lambda logits=logits, blank_id=blank_id: _decode_logits(
              logits, recognizer.vocabulary, blank_id
            ),
            "cpu",
          )
          for _ in range(repetitions)
        ]
      ),
      "end_to_end": summarize(
        [
          _measure(
            lambda record=record: recognizer.transcribe(
              load_audio(record.audio_path, 16_000).samples
            ),
            recognizer.metadata.device,
          )
          for _ in range(repetitions)
        ]
      ),
    }
    rows.append(
      {
        "utt_id": record.utt_id,
        "duration_sec": audio.duration_sec,
        "duration_group": _duration_group(audio.duration_sec),
        "language": record.language,
        "recording_id": record.recording_id or record.utt_id,
        "batch_size": 1,
        "batching_semantics": "single_utterance_real_corpus",
        **component,
        "real_time_factor_mean": component["end_to_end"]["mean_sec"]
        / audio.duration_sec,
        "throughput_audio_sec_per_sec": audio.duration_sec
        / component["end_to_end"]["mean_sec"],
      }
    )
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--manifest", help="Frozen real-corpus manifest")
  parser.add_argument("--real-corpus-limit", type=int, default=25)
  args = parser.parse_args()
  config = load_config(args.config)
  configure_caches(config)
  output = prepare_experiment(
    args.output,
    config,
    args.config,
    {"model_id": MODEL_ID, "model_revision": MODEL_REVISION},
  )
  settings = config["benchmark"]
  warmups, repetitions = (
    int(settings["warmup_iterations"]),
    int(settings["repetitions"]),
  )
  load_started = time.perf_counter()
  recognizer = recognizer_from_config(config)
  load_time = time.perf_counter() - load_started
  actual_device = recognizer.metadata.device
  if actual_device.startswith("cuda"):
    import torch

    torch.cuda.reset_peak_memory_stats(actual_device)

  measurements = []
  cold_recorded = False
  with tempfile.TemporaryDirectory(prefix="acousticxeus-benchmark-") as temporary:
    for duration in settings["durations_sec"]:
      waveform = np.zeros(round(float(duration) * 16_000), dtype=np.float32)
      audio_path = Path(temporary) / f"{duration}.wav"
      sf.write(audio_path, waveform, 16_000, subtype="FLOAT")
      for batch_size in settings["batch_sizes"]:
        batch = [waveform] * int(batch_size)
        cold = None
        if not cold_recorded:
          cold = _measure(
            lambda batch=batch: recognizer.transcribe_batch(batch), actual_device
          )
          cold_recorded = True
        for _ in range(warmups):
          recognizer.transcribe_batch(batch)
        model_times = [
          _measure(
            lambda batch=batch: [recognizer.frame_logits(item) for item in batch],
            actual_device,
          )
          for _ in range(repetitions)
        ]
        decode_times = [
          _measure(
            lambda batch=batch: recognizer.transcribe_batch(batch), actual_device
          )
          for _ in range(repetitions)
        ]
        cached_logits = recognizer.frame_logits(waveform)
        blank_id = recognizer._model.model.get_blank_id()
        decoding_only_times = [
          _measure(
            lambda cached_logits=cached_logits, blank_id=blank_id: _decode_logits(
              cached_logits, recognizer.vocabulary, blank_id
            ),
            "cpu",
          )
          for _ in range(repetitions)
        ]
        preprocessing_times = []
        end_to_end_times = []

        def preprocess_batch(
          batch_size: int = int(batch_size), audio_path: Path = audio_path
        ) -> list[np.ndarray]:
          return [load_audio(audio_path).samples for _ in range(batch_size)]

        for _ in range(repetitions):
          preprocessing_times.append(_measure(preprocess_batch, "cpu"))
          end_to_end_times.append(
            _measure(
              lambda: recognizer.transcribe_batch(preprocess_batch()), actual_device
            )
          )
        audio_seconds = float(duration) * int(batch_size)
        e2e = summarize(end_to_end_times)
        measurements.append(
          {
            "duration_sec": float(duration),
            "batch_size": int(batch_size),
            "batching_semantics": "sequential_exact_upstream_fallback",
            "cold_inference_sec": cold,
            "model_only": summarize(model_times),
            "decoding_only": summarize(decoding_only_times),
            "preprocessing_only": summarize(preprocessing_times),
            "inference_and_decoding": summarize(decode_times),
            "end_to_end": e2e,
            "real_time_factor_mean": e2e["mean_sec"] / audio_seconds,
            "throughput_audio_sec_per_sec": audio_seconds / e2e["mean_sec"],
            "throughput_utterances_per_sec": int(batch_size) / e2e["mean_sec"],
          }
        )

  snapshot = Path(recognizer.metadata.snapshot_path)
  checkpoint = snapshot / "model.safetensors"
  process = psutil.Process()
  real_corpus = (
    _real_corpus_measurements(
      recognizer, args.manifest, warmups, repetitions, args.real_corpus_limit
    )
    if args.manifest
    else []
  )
  profile = {
    "model": recognizer.metadata.to_dict(),
    "model_loading_time_sec": load_time,
    "checkpoint_size_bytes": checkpoint.stat().st_size
    if checkpoint.is_file()
    else None,
    "measurements": measurements,
    "real_corpus_measurements": real_corpus,
    "memory": {
      "peak_process_rss_bytes": _peak_rss_bytes(),
      "current_process_rss_bytes": process.memory_info().rss,
      "peak_gpu_allocated_bytes": None,
      "peak_gpu_reserved_bytes": None,
    },
    "compute_estimate": {
      "flops": None,
      "macs": None,
      "reason": (
        "No validated FLOP/MAC estimator supports the custom remote architecture."
      ),
    },
    "cumulative_depth_profiling": {
      "available": False,
      "actual_truncated_execution": False,
      "intermediate_heads_during_full_forward_are_not_truncated_execution": True,
      "reason": (
        "The pinned remote encoder exposes conditioned intermediate CTC heads but "
        "no verified early-stop API. Full-forward head timing is not reported as "
        "cumulative depth execution."
      ),
    },
    "runtime": {
      "cpu": platform.processor(),
      "logical_cpu_count": os.cpu_count(),
      "ram_bytes": psutil.virtual_memory().total,
      "operating_system": platform.platform(),
      "python_version": platform.python_version(),
      "dependencies": dependency_versions(),
      "process_thread_count": process.num_threads(),
      "configured_cpu_thread_counts": {
        name: os.environ.get(name)
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
      },
      "load_average": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
      "resource_contention_warning": (
        "Host load exceeded logical CPU count during profiling; rerun in an "
        "exclusive allocation."
        if hasattr(os, "getloadavg")
        and os.cpu_count()
        and os.getloadavg()[0] > os.cpu_count()
        else None
      ),
      "git_commit": git_commit(),
      "precision": recognizer.metadata.precision,
      "device": actual_device,
    },
  }
  if actual_device.startswith("cuda"):
    import torch

    profile["memory"]["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(
      actual_device
    )
    profile["memory"]["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved(
      actual_device
    )
    profile["runtime"]["gpu"] = torch.cuda.get_device_name(actual_device)
    profile["runtime"]["cuda_version"] = torch.version.cuda
  destination = output / "profile.json"
  destination.write_text(
    json.dumps(profile, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
  )
  print(json.dumps(profile, ensure_ascii=False, indent=2))


if __name__ == "__main__":
  main()
