"""Standard JSONL evaluation-manifest schema."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from src.artifacts import atomic_write_text


class ManifestError(ValueError):
  pass


@dataclass(frozen=True)
class ManifestRecord:
  utt_id: str
  audio_path: str
  dataset: str
  language: str
  speaker_id: str | None
  split: str
  reference_ipa: str | None
  duration_sec: float | None
  reference_type: str | None = None
  source_revision: str | None = None
  annotation_provenance: str | None = None
  original_phone_tokens: list[str] | None = None
  recording_id: str | None = None
  clip_start_sec: float | None = None
  clip_end_sec: float | None = None
  audio_sha256: str | None = None
  source_annotation: str | None = None
  annotation_type: str | None = None
  phone_intervals: list[dict[str, Any]] | None = None
  original_reference_ipa: str | None = None
  recovery_rule: str | None = None
  recovery_status: str | None = None

  @classmethod
  def from_dict(cls, value: dict[str, Any]) -> ManifestRecord:
    required = {
      "utt_id",
      "audio_path",
      "dataset",
      "language",
      "speaker_id",
      "split",
      "reference_ipa",
      "duration_sec",
    }
    missing = sorted(required - value.keys())
    if missing:
      raise ManifestError(f"Manifest record is missing fields: {', '.join(missing)}")
    allowed = {field.name for field in fields(cls)}
    extra = sorted(value.keys() - allowed)
    if extra:
      raise ManifestError(f"Unknown manifest fields: {', '.join(extra)}")
    try:
      return cls(**value)
    except TypeError as exc:
      raise ManifestError(f"Invalid manifest record: {exc}") from exc

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


def _validate_record(
  record: ManifestRecord, root: Path, allowed_splits: set[str] | None
) -> None:
  for name in ("utt_id", "audio_path", "dataset", "language", "split"):
    if not isinstance(getattr(record, name), str) or not getattr(record, name).strip():
      raise ManifestError(f"{record.utt_id or '<unknown>'}: {name} must be nonempty")
  if allowed_splits is not None and record.split not in allowed_splits:
    raise ManifestError(f"{record.utt_id}: split {record.split!r} is not allowed")
  if record.reference_ipa is not None and not isinstance(record.reference_ipa, str):
    raise ManifestError(f"{record.utt_id}: reference_ipa must be a string or null")
  if isinstance(record.reference_ipa, str) and not record.reference_ipa.strip():
    raise ManifestError(f"{record.utt_id}: reference_ipa cannot be blank")
  if record.duration_sec is not None and record.duration_sec <= 0:
    raise ManifestError(f"{record.utt_id}: duration_sec must be positive or null")
  if record.source_revision is not None and not record.source_revision.strip():
    raise ManifestError(f"{record.utt_id}: source_revision cannot be blank")
  if (record.clip_start_sec is None) != (record.clip_end_sec is None):
    raise ManifestError(f"{record.utt_id}: clip boundaries must be supplied together")
  if record.clip_start_sec is not None and (
    record.clip_start_sec < 0 or record.clip_end_sec <= record.clip_start_sec
  ):
    raise ManifestError(f"{record.utt_id}: invalid clip boundaries")
  if record.audio_sha256 is not None and (
    len(record.audio_sha256) != 64
    or any(char not in "0123456789abcdef" for char in record.audio_sha256)
  ):
    raise ManifestError(f"{record.utt_id}: audio_sha256 must be a lowercase SHA-256")
  audio = Path(record.audio_path).expanduser()
  if not audio.is_absolute():
    audio = root / audio
  if not audio.is_file():
    raise ManifestError(f"{record.utt_id}: audio does not exist: {audio}")
  if audio.suffix.lower() not in {".wav", ".flac"}:
    raise ManifestError(f"{record.utt_id}: expected WAV/FLAC audio, got {audio}")


def load_manifest(
  path: str | Path,
  *,
  validate_paths: bool = True,
  allowed_splits: Iterable[str] | None = None,
) -> list[ManifestRecord]:
  manifest_path = Path(path)
  split_set = set(allowed_splits) if allowed_splits is not None else None
  records: list[ManifestRecord] = []
  seen: set[str] = set()
  try:
    lines = manifest_path.read_text(encoding="utf-8").splitlines()
  except OSError as exc:
    raise ManifestError(f"Could not read manifest {manifest_path}: {exc}") from exc
  for line_number, line in enumerate(lines, 1):
    if not line.strip():
      continue
    try:
      value = json.loads(line)
    except json.JSONDecodeError as exc:
      raise ManifestError(
        f"{manifest_path}:{line_number}: invalid JSON: {exc}"
      ) from exc
    if not isinstance(value, dict):
      raise ManifestError(
        f"{manifest_path}:{line_number}: record must be a JSON object"
      )
    record = ManifestRecord.from_dict(value)
    if record.utt_id in seen:
      raise ManifestError(f"Duplicate utt_id {record.utt_id!r} at line {line_number}")
    seen.add(record.utt_id)
    if validate_paths:
      _validate_record(record, manifest_path.parent, split_set)
    records.append(record)
  if not records:
    raise ManifestError(f"Manifest contains no records: {manifest_path}")
  return records


def validate_manifest(
  path: str | Path, allowed_splits: Iterable[str] | None = None
) -> int:
  return len(load_manifest(path, allowed_splits=allowed_splits))


def write_manifest(records: Iterable[ManifestRecord], path: str | Path) -> None:
  payload = "".join(
    json.dumps(record.to_dict(), ensure_ascii=False) + "\n" for record in records
  )
  atomic_write_text(path, payload)


def audio_sha256(path: str | Path) -> str:
  """Fingerprint exact source bytes; clip coordinates are separate identity fields."""
  digest = hashlib.sha256()
  with Path(path).open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()
