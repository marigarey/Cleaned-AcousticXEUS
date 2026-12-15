"""Atomic, fingerprinted frame-sequence representation cache."""

from __future__ import annotations

import json
import os
import shutil
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from src.artifacts import (
  atomic_savez,
  atomic_write_json,
  atomic_write_text,
  sha256_json,
)
from src.config import file_sha256


class RepresentationCacheError(RuntimeError):
  pass


class RepresentationStorageLimit(RepresentationCacheError):
  pass


class StreamingRepresentations:
  """Read one frozen example on demand without writing representation shards."""

  def __init__(self, records, extract, *, identity, frame_counts):
    self.records = {row["utt_id"]: row for row in records}
    self.extract = extract
    self.fingerprint = sha256_json(
      {"schema": RepresentationCache.SCHEMA, **identity, "dtype": "float32"}
    )
    self.frame_counts = frame_counts

  def read(self, utt_id):
    item = self.extract(self.records[utt_id])
    if int(item["valid_mask"].sum()) != self.frame_counts[utt_id]:
      raise ValueError(f"Verified frame count changed for {utt_id}")
    return item


def estimate_representation_storage(
  valid_frames: int,
  dimensions: dict[str, int],
  *,
  bytes_per_value: int = 4,
  examples: int = 0,
  shard_overhead_bytes: int = 4096,
) -> dict[str, int]:
  if valid_frames < 0 or any(value < 1 for value in dimensions.values()):
    raise ValueError("Storage inputs must be nonnegative with positive dimensions")
  values = valid_frames * sum(dimensions.values()) * bytes_per_value
  masks_and_timestamps = valid_frames * (1 + 8)
  overhead = max(0, examples) * shard_overhead_bytes
  return {
    "representation_bytes": values,
    "mask_timestamp_bytes": masks_and_timestamps,
    "shard_overhead_bytes": overhead,
    "total_bytes": values + masks_and_timestamps + overhead,
  }


class RepresentationCache:
  SCHEMA = "phase3b-representation-cache-v1"

  def __init__(
    self,
    root: str | Path,
    *,
    identity: dict[str, Any],
    dtype: str = "float32",
    maximum_bytes: int | None = None,
    minimum_free_bytes: int = 0,
    minimum_free_inodes: int = 0,
    read_only: bool = False,
  ):
    if dtype not in {"float32", "float16"}:
      raise ValueError("Representation cache dtype must be float32 or float16")
    self.root = Path(root)
    self.shards = self.root / "shards"
    self.dtype = np.dtype(dtype)
    self.maximum_bytes = maximum_bytes
    self.minimum_free_bytes = minimum_free_bytes
    self.minimum_free_inodes = minimum_free_inodes
    self.read_only = read_only
    self.identity = {"schema": self.SCHEMA, **identity, "dtype": dtype}
    self.fingerprint = sha256_json(self.identity)
    identity_path = self.root / "identity.json"
    if identity_path.is_file():
      observed = json.loads(identity_path.read_text())
      if observed != self.identity:
        raise RepresentationCacheError("Representation cache identity mismatch")
    elif read_only:
      raise RepresentationCacheError(
        "Read-only representation cache identity is missing"
      )
    else:
      self.shards.mkdir(parents=True, exist_ok=True)
      atomic_write_json(identity_path, self.identity)

  def path(self, utt_id: str) -> Path:
    return self.shards / f"{sha256_json(utt_id)}.npz"

  def checksum_path(self, utt_id: str) -> Path:
    return self.path(utt_id).with_suffix(".npz.sha256")

  def _allocated(self) -> int:
    return sum(path.stat().st_size for path in self.root.rglob("*") if path.is_file())

  def admit(self, additional_bytes: int) -> None:
    usage = shutil.disk_usage(self.root)
    if (
      self.maximum_bytes is not None
      and self._allocated() + additional_bytes > self.maximum_bytes
    ):
      raise RepresentationStorageLimit("Representation cache storage budget exceeded")
    if usage.free - additional_bytes < self.minimum_free_bytes:
      raise RepresentationStorageLimit(
        "Representation cache free-space reserve exceeded"
      )
    stats = os.statvfs(self.root)
    if stats.f_files and stats.f_favail - 3 < self.minimum_free_inodes:
      raise RepresentationStorageLimit("Representation cache inode reserve exceeded")

  def has_valid(self, utt_id: str) -> bool:
    path = self.path(utt_id)
    checksum = self.checksum_path(utt_id)
    if not path.is_file() or not checksum.is_file():
      return False
    try:
      if checksum.read_text().strip() != file_sha256(path):
        return False
      with np.load(path, allow_pickle=False) as archive:
        return (
          str(archive["cache_fingerprint"]) == self.fingerprint
          and str(archive["utt_id"]) == utt_id
          and str(archive["content_sha256"]) == self._content_fingerprint(archive)
        )
    except (OSError, ValueError, KeyError):
      return False

  @staticmethod
  def _content_fingerprint(archive) -> str:
    keys = sorted(
      key for key in archive.files if key not in {"content_sha256", "cache_fingerprint"}
    )
    digest = sha256()
    for key in keys:
      value = np.asarray(archive[key])
      digest.update(key.encode())
      digest.update(value.dtype.str.encode())
      digest.update(str(value.shape).encode())
      digest.update(value.tobytes())
    return digest.hexdigest()

  def write(
    self,
    utt_id: str,
    representations: dict[str, np.ndarray],
    valid_mask: np.ndarray,
    timestamps: np.ndarray,
    metadata: dict[str, Any],
    **targets: np.ndarray,
  ) -> Path:
    if self.read_only:
      raise RepresentationCacheError("Cannot write to a read-only representation cache")
    if self.has_valid(utt_id):
      return self.path(utt_id)
    names = tuple(sorted(representations))
    frames = len(valid_mask)
    valid_mask = np.asarray(valid_mask, dtype=np.bool_)
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if valid_mask.shape != timestamps.shape or valid_mask.ndim != 1:
      raise ValueError("Cache mask and timestamp grid must be one-dimensional")
    if frames and (
      not np.isfinite(timestamps).all() or not np.all(np.diff(timestamps) > 0)
    ):
      raise ValueError("Cache timestamps must be finite and strictly increasing")
    arrays: dict[str, Any] = {
      "utt_id": np.asarray(utt_id),
      "valid_mask": valid_mask,
      "timestamps": timestamps,
      "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True)),
    }
    for name in names:
      value = np.asarray(representations[name])
      if value.ndim != 2 or value.shape[0] != frames or not np.isfinite(value).all():
        raise ValueError(f"Invalid cached representation {name!r}")
      arrays[f"representation__{name}"] = value.astype(self.dtype)
    for name, value in targets.items():
      array = np.asarray(value)
      if array.shape[:1] != (frames,):
        raise ValueError(f"Frame target {name!r} does not match cache grid")
      arrays[f"target__{name}"] = array
    arrays["content_sha256"] = np.asarray(self._fingerprint_arrays(arrays))
    arrays["cache_fingerprint"] = np.asarray(self.fingerprint)
    estimate = sum(np.asarray(value).nbytes for value in arrays.values()) + 4096
    self.admit(estimate)
    path = atomic_savez(self.path(utt_id), **arrays)
    atomic_write_text(self.checksum_path(utt_id), file_sha256(path) + "\n")
    return path

  @staticmethod
  def _fingerprint_arrays(arrays: dict[str, Any]) -> str:
    digest = sha256()
    for key in sorted(arrays):
      value = np.asarray(arrays[key])
      digest.update(key.encode())
      digest.update(value.dtype.str.encode())
      digest.update(str(value.shape).encode())
      digest.update(value.tobytes())
    return digest.hexdigest()

  def read(self, utt_id: str) -> dict[str, Any]:
    path = self.path(utt_id)
    if not self.has_valid(utt_id):
      raise RepresentationCacheError(f"Missing or corrupt cache shard for {utt_id}")
    with np.load(path, allow_pickle=False) as archive:
      result = {
        "utt_id": utt_id,
        "representations": {
          key.removeprefix("representation__"): np.asarray(archive[key])
          for key in archive.files
          if key.startswith("representation__")
        },
        "valid_mask": np.asarray(archive["valid_mask"]),
        "timestamps": np.asarray(archive["timestamps"]),
        "metadata": json.loads(str(archive["metadata_json"])),
        "targets": {
          key.removeprefix("target__"): np.asarray(archive[key])
          for key in archive.files
          if key.startswith("target__")
        },
        "path": str(path),
        "sha256": file_sha256(path),
      }
    return result
