"""An acoustic-only sidecar cache, independent of neural representations."""

import json
import shutil
from pathlib import Path

import numpy as np

from src.artifacts import atomic_savez, atomic_write_text, sha256_json
from src.config import file_sha256

from .acoustic import Track


class AcousticCache:
  def __init__(
    self, root, identity, *, mode="auto", maximum_bytes=None, minimum_free_bytes=0
  ):
    if mode not in {"auto", "disk", "stream", "readonly"}:
      raise ValueError(f"Unknown acoustic storage mode {mode}")
    self.root = Path(root)
    self.mode = mode
    self.fingerprint = sha256_json(identity)
    self.maximum = maximum_bytes
    self.reserve = minimum_free_bytes
    self.bytes = sum(path.stat().st_size for path in self.root.glob("*.npz"))
    self.hits = self.writes = self.streamed = 0

  def path(self, key):
    return self.root / f"{sha256_json([self.fingerprint, key])}.npz"

  def get(self, key, compute):
    path = self.path(key)
    checksum = path.with_suffix(".sha256")
    if self.mode != "stream" and path.is_file() and checksum.is_file():
      if checksum.read_text().strip() != file_sha256(path):
        raise ValueError(f"Corrupt acoustic shard: {path}")
      with np.load(path, allow_pickle=False) as data:
        if str(data["identity"]) != self.fingerprint or str(data["key"]) != sha256_json(
          key
        ):
          raise ValueError("Acoustic cache identity mismatch")
        groups = dict(json.loads(str(data["groups"])))
        tracks = tuple(
          Track(
            *(
              data[f"{prefix}_{field}"]
              for field in ("values", "status", "reliability", "times", "frame_valid")
            ),
            groups,
            json.loads(str(data[f"{prefix}_metadata"])),
          )
          for prefix in ("raw", "aligned")
        )
      self.hits += 1
      return tracks
    if self.mode == "readonly":
      raise ValueError(f"Missing or incomplete read-only acoustic shard: {path}")
    if self.mode == "stream":
      self.streamed += 1
      return compute()
    tracks = compute()
    arrays = {
      "identity": np.asarray(self.fingerprint),
      "key": np.asarray(sha256_json(key)),
      "groups": np.asarray(json.dumps(list(tracks[0].groups.items()))),
    }
    for prefix, track in zip(("raw", "aligned"), tracks, strict=True):
      for field in ("values", "status", "reliability", "times", "frame_valid"):
        arrays[f"{prefix}_{field}"] = getattr(track, field)
      arrays[f"{prefix}_metadata"] = np.asarray(json.dumps(track.metadata))
    upper = sum(array.nbytes for array in arrays.values()) + 8192
    self.root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(self.root).free
    if (
      self.maximum is not None and self.bytes + upper > self.maximum
    ) or free - upper < self.reserve:
      if self.mode == "disk":
        raise OSError("Acoustic cache storage budget or disk reserve exceeded")
      self.streamed += 1
      return tracks
    atomic_savez(path, **arrays)
    atomic_write_text(checksum, file_sha256(path) + "\n")
    self.writes += 1
    self.bytes += path.stat().st_size
    return tracks

  @staticmethod
  def estimate_bytes(raw_frames, neural_frames, width, examples):
    # Float32 value + uint8 state + float32 reliability + time/mask per frame.
    return (raw_frames + neural_frames) * (9 * width + 9) + 8192 * examples
