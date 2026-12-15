"""Benchmark matched full and truly truncated backbone execution."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

from src.audio import load_audio
from src.config import configure_caches, load_config
from src.models.phoneticxeus import recognizer_from_config
from src.profiling.stats import summarize

from .equivalence import evaluate
from .precision import check_precision
from .truncation import (
  executed_parameter_count,
  full_backbone_to_layer,
  truncate_backbone,
)


def _sync(device: str) -> None:
  if device.startswith("cuda"):
    import torch

    torch.cuda.synchronize(device)


def _measure(call, device: str) -> float:
  _sync(device)
  started = time.perf_counter()
  call()
  _sync(device)
  return time.perf_counter() - started


def _directory_size(path: Path) -> int | None:
  if not path.exists():
    return None
  return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


class _MemorySampler:
  """Sample process RSS only during one isolated execution path."""

  def __init__(self) -> None:
    self._process = psutil.Process()
    self._stop = threading.Event()
    self._thread: threading.Thread | None = None
    self.baseline_bytes = 0
    self.peak_bytes = 0

  def __enter__(self):
    self.baseline_bytes = self._process.memory_info().rss
    self.peak_bytes = self.baseline_bytes

    def sample() -> None:
      while not self._stop.wait(0.001):
        self.peak_bytes = max(
          self.peak_bytes, self._process.memory_info().rss
        )

    self._thread = threading.Thread(target=sample, daemon=True)
    self._thread.start()
    return self

  def __exit__(self, _kind, _value, _traceback) -> None:
    self.peak_bytes = max(self.peak_bytes, self._process.memory_info().rss)
    self._stop.set()
    if self._thread is not None:
      self._thread.join()


def _memory_worker(
  recognizer,
  audio_paths: list[str],
  *,
  layer: int,
  warmups: int,
  mode: str,
) -> dict:
  device = recognizer.metadata.device
  call_factory = (
    full_backbone_to_layer if mode == "full" else truncate_backbone
  )
  audio = [
    load_audio(path, recognizer.metadata.sampling_rate).samples
    for path in audio_paths
  ]
  if device.startswith("cuda"):
    import torch

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
  with _MemorySampler() as sampler:
    for samples in audio:
      for _ in range(warmups):
        call_factory(recognizer, samples, layer=layer)
      call_factory(recognizer, samples, layer=layer)
      _sync(device)
  result = {
    "mode": mode,
    "measurement_scope": "isolated_process_execution_window",
    "audio_recordings": len(audio),
    "sampled_process_rss_baseline_bytes": sampler.baseline_bytes,
    "sampled_process_rss_peak_bytes": sampler.peak_bytes,
    "sampled_process_rss_increase_bytes": (
      sampler.peak_bytes - sampler.baseline_bytes
    ),
    "peak_gpu_allocated_bytes": None,
    "peak_gpu_reserved_bytes": None,
  }
  if device.startswith("cuda"):
    result.update(
      {
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device),
      }
    )
  return result


def _isolated_memory_reports(
  config_path: str,
  audio_paths: list[str],
  *,
  layer: int,
  warmups: int,
) -> dict:
  reports = {}
  for mode in ("full", "truncated"):
    command = [
      sys.executable,
      "-m",
      "src.efficiency.benchmark",
      "--config",
      config_path,
      "--layer",
      str(layer),
      "--warmups",
      str(warmups),
      "--memory-mode",
      mode,
    ]
    for path in audio_paths:
      command.extend(("--audio", path))
    completed = subprocess.run(
      command,
      check=True,
      capture_output=True,
      text=True,
    )
    reports[mode] = json.loads(completed.stdout.strip().splitlines()[-1])
  return {
    "measurement_scope": "separate_isolated_process_per_execution_path",
    "combined_process_peak_reported": False,
    **reports,
  }


def benchmark(
  recognizer,
  audio_paths: list[str],
  *,
  layer: int,
  warmups: int,
  repetitions: int,
  cache_root: Path | None = None,
  memory: dict | None = None,
) -> dict:
  if warmups < 0 or repetitions < 1:
    raise ValueError("warmups must be nonnegative and repetitions must be positive")
  verification_started = time.perf_counter()
  checkpoint_identity = recognizer.verify_checkpoint()
  verification_sec = time.perf_counter() - verification_started
  device = recognizer.metadata.device
  records = []
  for audio_path in audio_paths:
    load_started = time.perf_counter()
    audio = load_audio(audio_path, recognizer.metadata.sampling_rate)
    audio_loading_sec = time.perf_counter() - load_started

    def full_call(samples=audio.samples):
      return full_backbone_to_layer(recognizer, samples, layer=layer)

    def truncated_call(samples=audio.samples):
      return truncate_backbone(recognizer, samples, layer=layer)

    cold_full = _measure(full_call, device)
    cold_truncated = _measure(truncated_call, device)
    for _ in range(warmups):
      full_call()
      truncated_call()
    full_times = [_measure(full_call, device) for _ in range(repetitions)]
    truncated_times = [
      _measure(truncated_call, device) for _ in range(repetitions)
    ]
    full_stats = summarize(full_times)
    truncated_stats = summarize(truncated_times)
    full_mean = full_stats["mean_sec"]
    truncated_mean = truncated_stats["mean_sec"]
    duration = audio.duration_sec
    full_components = full_backbone_to_layer(
      recognizer, audio.samples, layer=layer, profile_components=True
    )
    truncated_components = truncate_backbone(
      recognizer, audio.samples, layer=layer, profile_components=True
    )
    records.append(
      {
        "source_path": str(audio_path),
        "duration_sec": duration,
        "cold": {"full_sec": cold_full, "truncated_sec": cold_truncated},
        "warm": {"full": full_stats, "truncated": truncated_stats},
        "speedup_full_over_truncated": full_mean / truncated_mean,
        "latency_reduction": {
          "seconds": full_mean - truncated_mean,
          "percent": 100 * (full_mean - truncated_mean) / full_mean,
        },
        "real_time_factor": {
          "full": full_mean / duration,
          "truncated": truncated_mean / duration,
        },
        "throughput_audio_sec_per_sec": {
          "full": duration / full_mean,
          "truncated": duration / truncated_mean,
        },
        "component_latency_sec": {
          "audio_loading": audio_loading_sec,
          "full": full_components.metadata["component_latency_sec"],
          "truncated": truncated_components.metadata["component_latency_sec"],
          "note": (
            "Component profiling is a separate synchronized pass and is not "
            "included in warm latency samples."
          ),
        },
        "equivalence": evaluate(recognizer, audio.samples, layer),
      }
    )
  counts = executed_parameter_count(recognizer, layer)
  snapshot = Path(recognizer.metadata.snapshot_path)
  checkpoint = snapshot / "model.safetensors"
  resident, trainable = recognizer.parameter_counts()
  initialization = getattr(recognizer, "initialization_timings", {})
  return {
    "benchmark_revision": "checkpoint_verification_outside_timed_inference_v2",
    "benchmark_scope": "matched_preprocessing_backbone_and_selected_ctc_output",
    "cached_prediction_head_benchmark": False,
    "model": recognizer.metadata.to_dict(),
    "initialization_latency_sec": initialization,
    "checkpoint_validation": {
      "checkpoint_sha256": checkpoint_identity,
      "benchmark_preflight_sec": verification_sec,
      "preflight_reused_initialization_verification": True,
      "included_in_timed_inference": False,
      "explicit_revalidation_method": "revalidate_checkpoint",
    },
    "execution": {
      "full_encoder_layers": len(recognizer._model.model.encoder.encoders),
      "truncated_encoder_layers": layer,
      "actual_truncated_execution": True,
      "resident_parameters": resident,
      "trainable_resident_parameters": trainable,
      **counts,
    },
    "records": records,
    "memory": memory
    or {
      "measurement_scope": None,
      "combined_process_peak_reported": False,
      "full": None,
      "truncated": None,
      "reason": "Use the CLI to collect isolated per-path memory measurements.",
    },
    "storage": {
      "checkpoint_size_bytes": checkpoint.stat().st_size
      if checkpoint.is_file()
      else None,
      "cache_size_bytes": _directory_size(cache_root) if cache_root else None,
    },
    "precision_compatibility": {
      mode: check_precision(mode, device).__dict__
      for mode in ("float32", "float16", "bfloat16", "dynamic_int8")
    },
    "accuracy": {
      "per": None,
      "pfer": None,
      "reason": (
        "No reference manifest was supplied; numerical and prediction "
        "equivalence are reported per record."
      ),
    },
    "onnx": {
      "attempted": False,
      "feasible": None,
      "reason": (
        "Pinned remote E-Branchformer operators require an opt-in export "
        "validation; no substitutions were made."
      ),
    },
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", required=True)
  parser.add_argument("--audio", action="append", required=True)
  parser.add_argument("--layer", type=int, default=12)
  parser.add_argument("--warmups", type=int, default=2)
  parser.add_argument("--repetitions", type=int, default=5)
  parser.add_argument("--output")
  parser.add_argument(
    "--memory-mode", choices=("full", "truncated"), help=argparse.SUPPRESS
  )
  args = parser.parse_args()
  config = load_config(args.config)
  cache_root = configure_caches(config)
  if args.memory_mode:
    recognizer = recognizer_from_config(config)
    print(
      json.dumps(
        _memory_worker(
          recognizer,
          args.audio,
          layer=args.layer,
          warmups=args.warmups,
          mode=args.memory_mode,
        ),
        sort_keys=True,
      )
    )
    return
  if not args.output:
    parser.error("--output is required unless running an internal memory worker")
  memory = _isolated_memory_reports(
    args.config,
    args.audio,
    layer=args.layer,
    warmups=args.warmups,
  )
  recognizer = recognizer_from_config(config)
  report = benchmark(
    recognizer,
    args.audio,
    layer=args.layer,
    warmups=args.warmups,
    repetitions=args.repetitions,
    cache_root=cache_root,
    memory=memory,
  )
  serialization_started = time.perf_counter()
  json.dumps(report, indent=2, sort_keys=True)
  report["output_serialization"] = {
    "representative_json_serialization_sec": (
      time.perf_counter() - serialization_started
    )
  }
  rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
  destination = Path(args.output)
  destination.parent.mkdir(parents=True, exist_ok=True)
  destination.write_text(rendered, encoding="utf-8")
  print(rendered, end="")


if __name__ == "__main__":
  main()
