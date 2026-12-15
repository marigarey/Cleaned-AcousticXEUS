"""Crash-safe, resumable, bounded per-utterance CTC logit cache."""

from __future__ import annotations

import io
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from src.artifacts import atomic_write_bytes, atomic_write_json, sha256_json
from src.config import file_sha256


class CacheError(RuntimeError):
  pass


def estimate_logit_storage(
  durations_sec: list[float],
  vocabulary_size: int,
  heads: int,
  stride_sec: float,
  dtype: str,
) -> int:
  if vocabulary_size < 2 or heads < 1 or stride_sec <= 0:
    raise ValueError("Invalid cache geometry")
  itemsize = np.dtype(dtype).itemsize
  frames = sum(max(1, math.ceil(duration / stride_sec)) for duration in durations_sec)
  return int(
    frames * (vocabulary_size * heads * itemsize + 9) * 1.03
    + len(durations_sec) * 16384
  )


class LogitCache:
  def __init__(
    self,
    root: str | Path,
    *,
    identity: dict[str, Any],
    dtype: str = "float32",
    maximum_bytes: int | None = None,
    minimum_free_bytes: int = 0,
  ):
    self.root = Path(root)
    self.root.mkdir(parents=True, exist_ok=True)
    self.shards = self.root / "shards"
    self.shards.mkdir(exist_ok=True)
    self.dtype = np.dtype(dtype)
    if self.dtype not in {np.dtype("float16"), np.dtype("float32")}:
      raise ValueError("Cache dtype must be float16 or float32")
    self.maximum_bytes = maximum_bytes
    self.minimum_free_bytes = minimum_free_bytes
    if minimum_free_bytes < 0 or (maximum_bytes is not None and maximum_bytes < 0):
      raise ValueError("Storage limits must be nonnegative")
    self.identity = {**identity, "dtype": self.dtype.name}
    receipt = self.root / "identity.json"
    if receipt.is_file():
      existing = json.loads(receipt.read_text(encoding="utf-8"))
      if existing != self.identity:
        raise CacheError("Cache identity does not match this extraction")
    else:
      atomic_write_json(receipt, self.identity)
    self.used_bytes = self._used()

  def path(self, utt_id: str) -> Path:
    digest = sha256_json(utt_id)
    return self.shards / digest[:2] / f"{digest}.npz"

  def receipt_path(self, utt_id: str) -> Path:
    return self.path(utt_id).with_suffix(".json")

  def _used(self) -> int:
    return sum(path.stat().st_size for path in self.root.rglob("*") if path.is_file())

  def _admit(self, amount: int) -> None:
    if self.maximum_bytes is not None and self.used_bytes + amount > self.maximum_bytes:
      raise CacheError("CTC cache storage limit would be exceeded")
    if shutil.disk_usage(self.root).free - amount < self.minimum_free_bytes:
      raise CacheError("CTC cache minimum free-space reserve would be breached")

  def has_valid(self, utt_id: str) -> bool:
    path, receipt = self.path(utt_id), self.receipt_path(utt_id)
    if not path.is_file() or not receipt.is_file():
      return False
    try:
      metadata = json.loads(receipt.read_text(encoding="utf-8"))
      return (
        metadata["utt_id"] == utt_id
        and metadata["identity_sha256"] == sha256_json(self.identity)
        and metadata["sha256"] == file_sha256(path)
        and metadata["metadata_sha256"] == sha256_json(metadata["metadata"])
      )
    except (OSError, KeyError, json.JSONDecodeError):
      return False

  def write(
    self,
    utt_id: str,
    logits: dict[str, np.ndarray],
    *,
    valid_mask: np.ndarray,
    timestamps: np.ndarray,
    metadata: dict[str, Any],
  ) -> Path:
    if self.has_valid(utt_id):
      return self.path(utt_id)
    arrays = {
      f"logits__{name}": np.asarray(value, dtype=self.dtype)
      for name, value in logits.items()
    }
    if any(not np.isfinite(array).all() for array in arrays.values()):
      raise CacheError("Cache precision cannot represent these logits")
    arrays["valid_mask"] = np.asarray(valid_mask, dtype=np.bool_)
    arrays["timestamps"] = np.asarray(timestamps, dtype=np.float64)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    payload = buffer.getvalue()
    self._admit(len(payload) + 4096)
    path = self.path(utt_id)
    receipt_path = self.receipt_path(utt_id)
    old_size = sum(
      item.stat().st_size for item in (path, receipt_path) if item.exists()
    )
    atomic_write_bytes(path, payload)
    atomic_write_json(
      receipt_path,
      {
        "schema": "acousticxeus-ctc-cache-item-v1",
        "utt_id": utt_id,
        "sha256": file_sha256(path),
        "identity_sha256": sha256_json(self.identity),
        "heads": sorted(logits),
        "frames": len(valid_mask),
        "metadata": metadata,
        "metadata_sha256": sha256_json(metadata),
      },
    )
    self.used_bytes += path.stat().st_size + receipt_path.stat().st_size - old_size
    return path

  def read(
    self, utt_id: str
  ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict]:
    if not self.has_valid(utt_id):
      raise CacheError(f"Missing or corrupt cache item {utt_id!r}")
    with np.load(self.path(utt_id), allow_pickle=False) as archive:
      logits = {
        key.removeprefix("logits__"): archive[key].astype(np.float32)
        for key in archive.files
        if key.startswith("logits__")
      }
      mask = archive["valid_mask"]
      timestamps = archive["timestamps"]
    receipt = json.loads(self.receipt_path(utt_id).read_text(encoding="utf-8"))
    return logits, mask, timestamps, receipt["metadata"]
