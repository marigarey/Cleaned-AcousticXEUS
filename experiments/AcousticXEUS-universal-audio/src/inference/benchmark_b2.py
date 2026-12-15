"""Benchmark trained B2 full and fixed deployment in separate processes."""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.artifacts import atomic_write_json, atomic_write_text, sha256_json
from src.config import file_sha256, load_toml
from src.inference.deployment import (
  Runner,
  _json,
  _textgrid,
  discover_inputs,
  export_results,
  transcribe_record,
)
from src.inference.validate_b2 import development_cases


def distribution(values):
  return {
    "mean": float(np.mean(values)),
    "median": float(np.median(values)),
    "p95": float(np.quantile(values, 0.95)),
  }


def _sync(device):
  if device.startswith("cuda"):
    torch.cuda.synchronize(device)


def _rss_bytes():
  return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
    1 if sys.platform == "darwin" else 1024
  )


def _memory(device):
  result = {
    "peak_rss_bytes": _rss_bytes(),
    "peak_cuda_allocated_bytes": None,
    "peak_cuda_reserved_bytes": None,
  }
  if device.startswith("cuda"):
    result.update(
      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
      peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device),
    )
  return result


def _one(runner, record, options, export_path):
  components = {}
  encoder_started = 0.0
  encoder_seconds = 0.0

  def mark_start(_module, _inputs):
    nonlocal encoder_started
    _sync(runner.device)
    encoder_started = perf_counter()

  def mark_end(_module, _inputs, _output):
    nonlocal encoder_seconds
    _sync(runner.device)
    encoder_seconds += perf_counter() - encoder_started

  encoder = runner.recognizer._model.model.encoder
  before = encoder.register_forward_pre_hook(mark_start)
  after = encoder.register_forward_hook(mark_end, always_call=True)
  _sync(runner.device)
  started = perf_counter()
  try:
    report = transcribe_record(
      runner,
      record,
      maximum_chunk_sec=options["chunk_seconds"],
      context_sec=options["context_sec"],
      overlap_sec=options["overlap_sec"],
      normalize=False,
      diagnostics=False,
      profile=components,
    )
  finally:
    before.remove()
    after.remove()
  components["backbone_encoder_seconds"] = encoder_seconds
  serialization = perf_counter()
  export_results(export_path, [report], options["format"])
  if options["textgrid"]:
    atomic_write_text(export_path.with_suffix(".TextGrid"), _textgrid(report))
  components["serialization_and_write_seconds"] = perf_counter() - serialization
  _sync(runner.device)
  elapsed = perf_counter() - started
  expected = record.source.get("manifest_row", {}).get("audio_sha256")
  if expected and report["source_audio"]["sha256"] != expected:
    raise ValueError(f"{record.recording_id}: benchmark audio changed")
  return {
    "recording_id": record.recording_id,
    "seconds": elapsed,
    "audio_seconds": report["source_audio"]["duration_sec"],
    "audio_sha256": report["source_audio"]["sha256"],
    "tokens_sha256": sha256_json(report["phones"]),
    "components_seconds": components,
  }


def worker(job_path):
  job = _json(Path(job_path))
  options = job["options"]
  device = options["device"]
  if options["threads"] is not None:
    torch.set_num_threads(options["threads"])
  began = perf_counter()
  runner = Runner(
    options["bundle"],
    device,
    options["cache_dir"],
    execution_mode=job["mode"],
    validation=options["validation"],
    decoder_mode=options["decoder_mode"],
    resident_model_reduction=(
      job["mode"] == "fixed" and options["resident_model_reduction"]
    ),
    resident_validation=options["resident_validation"],
  )
  if (
    job["mode"] == "fixed"
    and options["resident_model_reduction"]
    and not runner.execution["resident_model_reduction"]["effective"]
  ):
    raise ValueError(
      "Resident benchmark requires a passing resident validation receipt"
    )
  _sync(device)
  initialization = perf_counter() - began
  records = {
    item.recording_id: item
    for item in discover_inputs(options["input"], recursive=True)
  }
  ordered = [records[key] for key in job["recording_ids"]]
  export_path = Path(job_path).with_suffix(".transcription")
  cold = _one(runner, ordered[0], options, export_path)
  cold_memory = _memory(device)
  for index in range(options["warmups"]):
    _one(runner, ordered[index % len(ordered)], options, export_path)
  if device.startswith("cuda"):
    torch.cuda.reset_peak_memory_stats(device)
  rows = []
  for repetition in range(options["repetitions"]):
    for record in ordered:
      rows.append(
        {"repetition": repetition, **_one(runner, record, options, export_path)}
      )
  atomic_write_json(
    job["result"],
    {
      "pid": os.getpid(),
      "mode": job["mode"],
      "initialization_seconds": initialization,
      "recognizer_initialization": runner.recognizer.initialization_timings,
      "cold_inference": cold,
      "cold_memory": cold_memory,
      "warm_memory": _memory(device),
      "warm_rss_scope": "process high-water mark including initialization",
      "rows": rows,
      "execution": runner.execution,
      "bundle_bytes": runner.path.stat().st_size,
      "trained_checkpoint_bytes": runner.context.get("source", {}).get(
        "checkpoint_bytes"
      ),
      "backbone_checkpoint_bytes": (runner.recognizer._snapshot / "model.safetensors")
      .stat()
      .st_size,
    },
  )


def summarize(worker_report):
  rows = worker_report["rows"]
  by_recording = defaultdict(list)
  components = defaultdict(list)
  for row in rows:
    by_recording[row["recording_id"]].append(row["seconds"])
    for key, value in row["components_seconds"].items():
      components[key].append(value)
  seconds = sum(row["seconds"] for row in rows)
  audio = sum(row["audio_seconds"] for row in rows)
  return {
    "latency_seconds": distribution([row["seconds"] for row in rows]),
    "real_time_factor": seconds / audio,
    "audio_seconds_per_second": audio / seconds,
    "by_recording": {key: distribution(values) for key, values in by_recording.items()},
    "components_seconds": {
      key: distribution(values) for key, values in components.items()
    },
  }


def compare_workers(full, fixed):
  def indexed(report):
    return {
      (row["recording_id"], row["repetition"]): (
        row["audio_sha256"],
        row["tokens_sha256"],
      )
      for row in report["rows"]
    }

  if full["pid"] == fixed["pid"] or indexed(full) != indexed(fixed):
    raise ValueError(
      "Benchmark requires isolated workers with identical audio and predictions"
    )
  metrics = {"full": summarize(full), "fixed": summarize(fixed)}
  baseline = metrics["full"]["latency_seconds"]["mean"]
  optimized = metrics["fixed"]["latency_seconds"]["mean"]
  return {
    **metrics,
    "mean_speedup": baseline / optimized,
    "mean_latency_reduction_percent": 100 * (1 - optimized / baseline),
  }


def select_recordings(source, limit, seed):
  import soundfile as sf

  candidates = []
  for record in discover_inputs(source, recursive=True):
    row = record.source.get("manifest_row", {})
    if row.get("partition", row.get("split")) in {"protected", "test"}:
      raise ValueError("Use development recordings for benchmarking")
    # Use actual timings, including for bare audio directories.
    duration = sf.info(record.path).duration
    candidates.append(
      {
        "utt_id": record.recording_id,
        "duration_sec": duration,
        "recording_cluster": row.get("recording_cluster") or record.recording_id,
        "cohort": "full_utterance",
        "partition": "development",
      }
    )
  if not candidates:
    raise ValueError("No benchmark recordings")
  return [row["utt_id"] for row in development_cases(candidates, limit, seed)]


def benchmark(args):
  if args.input:
    args.input = str(Path(args.input).resolve())
  args.bundle = str(Path(args.bundle).resolve())
  args.validation = str(Path(args.validation).resolve())
  receipt = _json(Path(args.validation))
  if receipt.get("validated") is not True:
    raise ValueError("Use a passing end-to-end equivalence receipt")
  reports = {}
  order = ("full", "fixed") if args.seed % 2 == 0 else ("fixed", "full")
  with tempfile.TemporaryDirectory(prefix="acousticxeus-b2-") as work:
    options = vars(args).copy()
    if args.prepare:
      path = Path(args.prepare).resolve()
      records = _json(path)["records"]
      cases = development_cases(
        [row for row in records if row["cohort"] == "full_utterance"],
        args.limit or None,
        args.seed,
      )
      selected = [row["utt_id"] for row in cases]
      manifest = Path(work) / "development.jsonl"
      atomic_write_text(
        manifest,
        "".join(
          json.dumps(
            {
              "recording_id": row["utt_id"],
              "audio_path": row["audio_path"],
              "recording_cluster": row["recording_cluster"],
              "audio_sha256": row["audio_sha256"],
            }
          )
          + "\n"
          for row in cases
        ),
      )
      options["input"] = str(manifest)
    else:
      selected = select_recordings(args.input, args.limit or None, args.seed)
    for mode in order:
      job = Path(work) / f"{mode}.json"
      result = Path(work) / f"{mode}-result.json"
      atomic_write_json(
        job,
        {
          "options": options,
          "mode": mode,
          "recording_ids": selected,
          "result": str(result),
        },
      )
      started = perf_counter()
      subprocess.run(
        [sys.executable, "-m", "src.inference.benchmark_b2", "--worker", str(job)],
        check=True,
      )
      reports[mode] = _json(result)
      reports[mode]["worker_total_seconds"] = perf_counter() - started
  comparison = compare_workers(reports["full"], reports["fixed"])
  output = Path(args.output)
  device = args.device.split(":")[0]
  name = f"profile-{device}.json"
  provenance = {
    "bundle_sha256": receipt["identity"]["bundle_sha256"],
    "equivalence_sha256": file_sha256(args.validation),
    "prepare_sha256": file_sha256(args.prepare) if args.prepare else None,
  }
  for path in output.glob("profile-*.json"):
    if _json(path)["provenance"]["bundle_sha256"] != provenance["bundle_sha256"]:
      raise ValueError("Use a separate output directory for a different bundle")
  atomic_write_json(
    output / name,
    {
      "schema": "acousticxeus-b2-profile-v1",
      "device": args.device,
      "precision": "float32",
      "worker_order": order,
      "recording_ids": selected,
      "options": vars(args),
      "provenance": provenance,
      "workers": reports,
      "comparison": comparison,
    },
  )
  summary = {}
  for path in sorted(output.glob("profile-*.json")):
    profile = _json(path)
    summary[profile["device"]] = {
      key: profile["comparison"][key]
      for key in ("mean_speedup", "mean_latency_reduction_percent")
    }
    summary[profile["device"]]["recordings"] = len(profile["recording_ids"])
    summary[profile["device"]]["modes"] = {
      mode: {
        "execution": row["execution"],
        "cold_memory": row["cold_memory"],
        "warm_memory": row["warm_memory"],
      }
      for mode, row in profile["workers"].items()
    }
  atomic_write_json(output / "execution_summary.json", summary)
  lines = [
    "# B2 optimized inference",
    "",
    f"Bundle SHA-256 `{provenance['bundle_sha256']}`",
    "",
  ]
  for hardware, values in summary.items():
    lines.append(
      f"- {hardware} · {values['recordings']} recordings · "
      f"{values['mean_speedup']:.3f}× mean warm speedup · "
      f"{values['mean_latency_reduction_percent']:.2f}% latency reduction"
    )
  lines.extend(
    (
      "",
      "Each execution mode ran in its own process. Raw profiles "
      "include case-level timing, cold-start measurements, and memory.",
    )
  )
  atomic_write_text(output / "optimized_inference_report.md", "\n".join(lines) + "\n")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  for key in ("input", "bundle", "validation", "output", "cache-dir", "settings"):
    parser.add_argument(f"--{key}")
  parser.add_argument("--device", default="cpu")
  parser.add_argument(
    "--prepare", help="Use full development utterances from prepare.json"
  )
  parser.add_argument("--decoder-mode", choices=("greedy", "frozen"))
  parser.add_argument("--format", choices=("json", "jsonl", "csv", "txt"))
  parser.add_argument("--textgrid", action="store_true", default=None)
  parser.add_argument("--resident-model-reduction", action="store_true", default=None)
  parser.add_argument("--resident-validation")
  for key in ("warmups", "repetitions", "seed", "limit", "threads"):
    parser.add_argument(f"--{key}", type=int)
  for key in ("chunk-seconds", "context-sec", "overlap-sec"):
    parser.add_argument(f"--{key}", type=float)
  parser.add_argument("--worker", help=argparse.SUPPRESS)
  args = parser.parse_args()
  if args.worker:
    worker(args.worker)
    return
  if not all((args.bundle, args.validation, args.output)) or bool(args.input) == bool(
    args.prepare
  ):
    parser.error(
      "Specify --bundle, --validation, --output, and one of --input or --prepare"
    )
  if args.device.split(":")[0] not in {"cpu", "cuda"}:
    parser.error("Benchmark device must be CPU or CUDA")
  settings = load_toml(args.settings).get("benchmark", {}) if args.settings else {}
  defaults = {
    "warmups": 2,
    "repetitions": 3,
    "seed": 4901,
    "limit": 18,
    "chunk_seconds": 30.0,
    "context_sec": 1.0,
    "overlap_sec": 0.5,
    "format": "json",
    "textgrid": False,
    "decoder_mode": "frozen",
    "resident_model_reduction": False,
  }
  for key, value in defaults.items():
    if getattr(args, key) is None:
      setattr(args, key, settings.get(key, value))
  if args.warmups < 0 or args.repetitions < 1 or args.limit < 0:
    parser.error("Expected nonnegative warmups/limit and positive repetitions")
  benchmark(args)


if __name__ == "__main__":
  main()
