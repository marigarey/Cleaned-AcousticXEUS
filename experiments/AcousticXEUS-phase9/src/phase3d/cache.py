"""Strict read-only cache attachment validation for concurrent Phase 3D runs."""

from __future__ import annotations

import json
from pathlib import Path

from src.artifacts import sha256_json
from src.config import file_sha256

REQUIRED_IDENTITY_FIELDS = (
  "source_audio",
  "crop_geometry",
  "checkpoint_identity",
  "frame_alignment",
  "feature_schema",
  "normalization_identity",
  "partition_membership",
)


def verify_cache_compatibility(
  observed, expected, *, required=REQUIRED_IDENTITY_FIELDS
):
  missing = [name for name in required if name not in observed or name not in expected]
  if missing:
    raise ValueError(f"Incomplete cache identity; missing {missing}")
  changed = [name for name in required if observed[name] != expected[name]]
  if changed:
    raise ValueError(f"Incompatible cache identity fields: {changed}")
  return sha256_json({name: observed[name] for name in required})


class ReadOnlyCacheAttachment:
  """Validate an immutable cache receipt and expose only verified shard paths."""

  def __init__(self, root, expected_identity, *, receipt="attachment.json"):
    self.root = Path(root).resolve()
    path = self.root / receipt
    if not path.is_file():
      raise ValueError("Read-only cache attachment receipt is missing")
    payload = json.loads(path.read_text())
    self.fingerprint = verify_cache_compatibility(
      payload.get("identity", {}), expected_identity
    )
    if payload.get("fingerprint") != self.fingerprint:
      raise ValueError("Read-only cache attachment fingerprint differs")
    self.members = payload.get("members", {})
    if not self.members:
      raise ValueError("Read-only cache attachment has no partition membership")

  def path(self, utterance_id):
    entry = self.members.get(utterance_id)
    if not entry:
      raise KeyError(f"Utterance {utterance_id!r} is absent from attached cache")
    path = self.root / entry["path"]
    if not path.is_file() or file_sha256(path) != entry.get("sha256"):
      raise ValueError(f"Attached cache shard is missing or corrupt: {utterance_id}")
    return path
