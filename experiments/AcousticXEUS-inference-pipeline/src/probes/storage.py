"""Estimate and enforce probe storage without deleting completed artifacts."""

from __future__ import annotations

import json
import math
import os
import resource
import shutil
import sys
from pathlib import Path
from time import perf_counter

from src.artifacts import atomic_write_bytes, atomic_write_json
from src.probes.alignment import CLASS, NUMERIC
from src.probes.targets import ACOUSTIC_COLUMNS
from src.representations.extraction import estimate_storage

GIB = 2**30


class StorageLimitError(RuntimeError):
  pass


def allocated(path: Path) -> int:
  if path.is_file():
    return path.stat().st_blocks * 512
  if not path.exists():
    return 0
  total = 0
  for directory, folders, names in os.walk(path):
    total += Path(directory).stat().st_blocks * 512
    # Reused or linked input trees are outside the run footprint.
    folders[:] = [name for name in folders if not (Path(directory) / name).is_symlink()]
    for name in names:
      total += (Path(directory) / name).lstat().st_blocks * 512
  return total


def npz_write_bound(arrays: dict) -> int:
  # Leave room for DEFLATE expansion, per-member headers, and block rounding.
  return sum(math.ceil(array.nbytes * 1.01) + 512 for array in arrays.values()) + 8192


class StorageGuard:
  def __init__(self, root: Path, maximum: float | None, minimum_free: float | None):
    if any(
      value is not None and (not math.isfinite(value) or value < 0)
      for value in (maximum, minimum_free)
    ):
      raise ValueError("Storage limits must be finite nonnegative GiB values")
    self.root = root
    self.maximum = int(maximum * GIB) if maximum is not None else None
    self.minimum_free = int(minimum_free * GIB) if minimum_free is not None else None
    self.used = self.peak = 0
    self.refresh()

  def refresh(self) -> None:
    self.used = allocated(self.root)
    self.peak = max(self.peak, self.used)

  def observe(self, used: int) -> None:
    self.used = used
    self.peak = max(self.peak, used)

  def admit(self, amount: int, operation: str) -> None:
    if self.maximum is None and self.minimum_free is None:
      return
    available = shutil.disk_usage(self.root).free
    if self.maximum is not None and self.used + amount > self.maximum:
      raise StorageLimitError(
        f"Storage budget would be exceeded during {operation}: "
        f"used={self.used}, next_write_bound={amount}, max={self.maximum} bytes"
      )
    if self.minimum_free is not None and available - amount < self.minimum_free:
      raise StorageLimitError(
        f"Minimum free space would be breached during {operation}: "
        f"available={available}, next_write_bound={amount}, "
        f"min={self.minimum_free} bytes"
      )

  def committed(self, path: Path, *, replaced: int = 0) -> None:
    self.observe(self.used + allocated(path) - replaced)

  def progress(
    self,
    *,
    completed: int,
    total: int,
    started: float,
    resumed: int,
    projected: int,
    phase: str,
    projected_final: int | None = None,
  ) -> None:
    elapsed = perf_counter() - started
    print(
      json.dumps(
        {
          "event": "storage_progress",
          "phase": phase,
          "completed_utterances": completed,
          "total_utterances": total,
          "resumed_utterances": resumed,
          "utterances_per_second": (completed - resumed) / elapsed
          if elapsed > 0
          else 0,
          "current_storage_bytes": self.used,
          "projected_aligned_storage_bytes": projected,
          "projected_final_storage_bytes": projected_final
          if projected_final is not None
          else projected,
          "available_filesystem_bytes": shutil.disk_usage(self.root).free,
        }
      ),
      file=sys.stderr,
      flush=True,
    )


def estimate(
  records, rows: list[dict], config: dict, *, compact: bool, retain_logits: bool
) -> dict:
  durations = [r.duration_sec for r in records]
  layers = config["extraction"]["layers"]
  dimension = config["extraction"]["estimated_layer_dimensions"]
  hop = config["extraction"]["estimated_stride_sec"]
  acoustic_hop = config.get("acoustic", {}).get("hop_sec", 0.010)
  width = min(dimension, config["alignment"]["max_dimension"])
  phone_width = min(
    dimension * (2 if config["alignment"]["pool_std"] else 1),
    config["alignment"]["max_dimension"],
  )
  frame_counts = [math.ceil(d / acoustic_hop) for d in durations]
  phone_counts = [sum(i["kind"] == "known" for i in row["intervals"]) for row in rows]
  frames, phones = sum(frame_counts), sum(phone_counts)
  full = estimate_storage(durations, len(layers), dimension, hop)
  logits = estimate_storage(durations, 1, 428, hop)
  projected = 4 * len(layers) * (frames * width + phones * phone_width)
  packing_metadata = (
    (frames + phones) * 4 * (2 + len(NUMERIC) + len(CLASS) + len(ACOUSTIC_COLUMNS))
  )
  matrices = projected + packing_metadata
  if not compact:
    matrices += 4 * (frames * width + phones * phone_width)
  # Shard metadata includes repeated numeric targets, short Unicode labels and
  # ZIP/receipt overhead. Use a planning allowance, not a compression guarantee.
  alignment = projected + (frames + phones) * 320 + len(records) * 16384
  acoustic = frames * 480 + len(records) * 4096
  test_frames = sum(
    n for row, n in zip(rows, frame_counts, strict=True) if row["partition"] == "test"
  )
  test_phones = sum(
    n for row, n in zip(rows, phone_counts, strict=True) if row["partition"] == "test"
  )
  tasks = sum(len(selected) for selected in config["targets"].values())
  predictions = (test_frames + test_phones) * tasks * (16 + 8 * len(layers))
  persistent = alignment + predictions + (logits if retain_logits or not compact else 0)
  if not compact:
    persistent += full + acoustic + matrices
  transient = matrices if compact else 0
  peak_clip = max(frame_counts, default=0) * (480 + 4 * len(layers) * width) + 65536
  return {
    "clips": len(records),
    "audio_seconds": sum(durations),
    "compact": compact,
    "estimated_fp32_representation_bytes": full,
    "estimated_fp32_final_logit_bytes": logits,
    "estimated_persistent_full_representation_bytes": 0 if compact else full,
    "estimated_persistent_final_logit_bytes": logits
    if retain_logits or not compact
    else 0,
    "estimated_aligned_shard_bytes": alignment,
    "estimated_acoustic_feature_bytes": acoustic,
    "estimated_persistent_acoustic_feature_bytes": 0 if compact else acoustic,
    "estimated_packed_matrix_bytes": matrices,
    "estimated_prediction_bytes": predictions,
    "estimated_persistent_bytes": persistent,
    "estimated_peak_temporary_bytes": max(transient, peak_clip),
    "estimated_peak_run_bytes": persistent + max(transient, peak_clip),
    "assumptions": {
      "dimensions_per_layer": dimension,
      "stride_sec": hop,
      "frame_upper_bound": frames,
      "phone_upper_bound": phones,
      "acoustic_hop_sec": acoustic_hop,
      "matched_frame_width": width,
      "matched_phone_width": phone_width,
    },
    "scope": "Planning estimate. Validity, compression and filesystem overhead vary.",
  }


def resources(root: Path, started: float, peak: int, gpu: dict | None) -> dict:
  rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  return {
    "wall_sec": perf_counter() - started,
    "persistent_storage_bytes": allocated(root),
    "peak_observed_storage_bytes": max(peak, allocated(root)),
    "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
    "gpu_memory": gpu,
    "measurement_scope": (
      "Storage sampled at artifact boundaries. RSS is process-lifetime peak."
    ),
  }


def publish_bytes(path: Path, data: bytes, guard: StorageGuard | None = None) -> None:
  previous = 0
  if guard is not None:
    previous = allocated(path)
    guard.admit(len(data) + 8192, f"publishing {path.name}")
  atomic_write_bytes(path, data)
  if guard is not None:
    guard.committed(path, replaced=previous)


def publish_json(path: Path, value: dict, guard: StorageGuard | None = None) -> None:
  if guard is None:
    atomic_write_json(path, value)
  else:
    data = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    publish_bytes(path, data.encode(), guard)
