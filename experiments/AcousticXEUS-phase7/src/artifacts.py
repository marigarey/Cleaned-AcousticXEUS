"""Deterministic fingerprints and crash-safe artifact publication."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def canonical_json(value: Any) -> str:
  return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(value: Any) -> str:
  return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def atomic_write_text(path: str | Path, text: str) -> Path:
  """Publish UTF-8 text with fsync + same-directory atomic replacement."""
  return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
  """Publish bytes with fsync and same-directory atomic replacement."""
  destination = Path(path)
  destination.parent.mkdir(parents=True, exist_ok=True)
  descriptor, temporary = tempfile.mkstemp(
    prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
  )
  try:
    with os.fdopen(descriptor, "wb") as handle:
      handle.write(data)
      handle.flush()
      os.fsync(handle.fileno())
    Path(temporary).replace(destination)
  except BaseException:
    Path(temporary).unlink(missing_ok=True)
    raise
  return destination


def atomic_write_json(path: str | Path, value: Any) -> Path:
  return atomic_write_text(
    path,
    json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
  )


def atomic_savez(path: str | Path, **arrays: Any) -> Path:
  destination = Path(path)
  destination.parent.mkdir(parents=True, exist_ok=True)
  descriptor, temporary = tempfile.mkstemp(
    prefix=f".{destination.name}.", suffix=".npz", dir=destination.parent
  )
  os.close(descriptor)
  try:
    np.savez_compressed(temporary, **arrays)
    Path(temporary).replace(destination)
  except BaseException:
    Path(temporary).unlink(missing_ok=True)
    raise
  return destination
