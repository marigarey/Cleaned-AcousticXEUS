"""Source tier indexing and exact DoReCo waveform verification."""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
from io import TextIOWrapper
from pathlib import Path
from urllib.parse import unquote
from zipfile import ZipFile

import numpy as np
import soundfile as sf


def digest(path: Path) -> str:
  with path.open("rb") as handle:
    return hashlib.file_digest(handle, "sha256").hexdigest()


def file_identity(path: Path) -> tuple[int, ...]:
  stat = path.stat()
  return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _archive_rows(archives, recording_names):
  for path, sha in archives.items():
    initial = file_identity(path)
    with ZipFile(path) as archive:
      members = [name for name in archive.namelist() if name.endswith("_ph.csv")]
      if len(members) != 1:
        raise ValueError(f"{path}: expected exactly one original _ph.csv tier")
      member = members[0]
      with TextIOWrapper(archive.open(member), encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"file", "speaker", "ref", "start", "end", "ph"} <= set(
          reader.fieldnames or ()
        ):
          raise ValueError(f"{path}: unexpected DoReCo phone tier columns")
        for row in reader:
          if row["file"] not in recording_names:
            continue
          try:
            start, end = float(row["start"]), float(row["end"])
          except (TypeError, ValueError):
            continue
          if 0 <= start < end < float("inf"):
            yield sha, row["file"], start, end, member, row
    if file_identity(path) != initial:
      raise ValueError(f"Annotation archive changed while being indexed: {path}")


def _speaker(raw: str) -> str | None:
  speaker = raw.strip()
  return None if speaker.lower() in {"", "na", "n/a", "****"} else speaker


class SourcePhoneIndex:
  """Store sorted start coordinates for both archived identity formats."""

  def __init__(self, rows):
    by_ref, by_id = defaultdict(list), defaultdict(list)
    for item in sorted(rows, key=lambda entry: entry[0]):
      row = item[3]
      by_ref[row["speaker"], row["ref"]].append(item)
      by_id[row.get("ph_ID"), _speaker(row["speaker"]), row["ph"]].append(item)
    self.by_ref = {
      key: ([row[0] for row in items], items) for key, items in by_ref.items()
    }
    self.by_id = {
      key: ([row[0] for row in items], items) for key, items in by_id.items()
    }
    self.size = sum(len(items) for items in by_ref.values())

  def match(self, legacy, item, lower, upper):
    if item is None:
      starts, candidates = self.by_ref.get(legacy, ([], []))
    else:
      key = item["annotation_id"], item["speaker"], item["original"]
      starts, candidates = self.by_id.get(key, ([], []))
    return candidates[bisect_left(starts, lower) : bisect_right(starts, upper)]


def index_source_tiers(paths, recording_names):
  """Read small annotation sets in memory for tests and interactive callers."""
  tables = defaultdict(list)
  for sha, name, start, end, member, row in _archive_rows(
    {path: digest(path) for path in paths}, recording_names
  ):
    tables[sha, name].append((start, end, member, row))
  return {key: SourcePhoneIndex(rows) for key, rows in tables.items()}


def write_index(path: Path, archives: dict, names: set[str]) -> None:
  """Parse each ZIP once and stage source evidence on disk for worker access."""
  with closing(sqlite3.connect(path)) as db, db:
    db.execute("CREATE TABLE phones (archive, recording, start, end, member, raw)")
    db.executemany(
      "INSERT INTO phones VALUES (?, ?, ?, ?, ?, ?)",
      (
        (sha, name, start, end, member, json.dumps(row, ensure_ascii=False))
        for sha, name, start, end, member, row in _archive_rows(archives, names)
      ),
    )
    db.execute("CREATE INDEX recording_tier ON phones(archive, recording)")


def read_index(db: sqlite3.Connection, sha: str, recording: str) -> SourcePhoneIndex:
  rows = db.execute(
    "SELECT start, end, member, raw FROM phones WHERE archive=? AND recording=?",
    (sha, recording),
  )
  return SourcePhoneIndex(
    (start, end, member, json.loads(raw)) for start, end, member, raw in rows
  )


def match_source_phones(
  metadata, target, source_rows: SourcePhoneIndex, origin, frames, rate
):
  """Bind the archived clip-relative tier to immutable recording-relative rows."""
  provenance = metadata["provenance"]
  archived = target["phone_annotations"]["annotations"]
  original = provenance.get("source_phones")
  if original is not None and len(original) != len(archived):
    raise ValueError("Source and archived phone counts disagree")
  example = unquote(target["example_id"].rsplit(":", 1)[-1])
  legacy_speaker, separator, legacy_ref = example.partition(":")
  if original is None and (not separator or legacy_ref != provenance["utterance_ref"]):
    raise ValueError("Cannot verify the archived source speaker/reference key")
  evidence = []
  tolerance = 1 / rate + 1e-8
  duration = frames / rate
  for index, annotation in enumerate(archived):
    left, right = annotation["start_seconds"], annotation["end_seconds"]
    item = original[index] if original is not None else None
    candidates = source_rows.match(
      (legacy_speaker, legacy_ref),
      item,
      origin + left - tolerance,
      origin + left + tolerance,
    )
    matches = []
    for start, end, member, row in candidates:
      if not (
        abs(max(0, start - origin) - left) <= 1e-8
        and abs(min(duration, end - origin) - right) <= 1e-8
        and start >= origin - tolerance
        and end <= origin + duration + tolerance
      ):
        continue
      if item is not None and (
        abs(start - item["start_seconds"]) > 1e-8
        or abs(end - item["end_seconds"]) > 1e-8
      ):
        continue
      matches.append((member, row))
    if len(matches) != 1:
      raise ValueError(
        f"Phone {index}: expected one original ph row, got {len(matches)}"
      )
    member, row = matches[0]
    evidence.append({"member": member, "row": row})
  return evidence


class RecordingAudio:
  """One open recording and at most one bounded, forward read-ahead window."""

  def __init__(self, source: sf.SoundFile, cache_bytes: int = 0):
    self.source = source
    self.rate, self.channels, self.frames = (
      source.samplerate,
      source.channels,
      source.frames,
    )
    self.cache_frames = cache_bytes // (4 * self.channels)
    self.window_start = 0
    self.window = np.empty((0, self.channels), dtype=np.float32)

  def read(self, first: int, last: int) -> np.ndarray:
    if self.window_start <= first and last <= self.window_start + len(self.window):
      return self.window[first - self.window_start : last - self.window_start]
    source = self.source
    if source.tell() != first:
      source.seek(first)
    if last - first > self.cache_frames:
      return source.read(last - first, dtype="float32", always_2d=True)
    self.window = source.read(
      min(self.cache_frames, self.frames - first), dtype="float32", always_2d=True
    )
    self.window_start = first
    return self.window[: last - first]


def verify_open_clip(
  clip: Path, source: RecordingAudio, segment: dict
) -> tuple[int, int, int, int]:
  waveform, rate = sf.read(clip, dtype="float64", always_2d=True)
  frames = len(waveform)
  first = round(segment["start_seconds"] * rate)
  last = round(segment["end_seconds"] * rate)
  if (
    segment.get("start_sample", first),
    segment.get("end_sample", last),
    segment.get("source_sample_rate", rate),
  ) != (first, last, rate) or any(
    abs(segment[key] - sample / rate) > 1e-8
    for key, sample in (("start_seconds", first), ("end_seconds", last))
  ):
    raise ValueError("Recording sample coordinates disagree with archived times")
  if (
    (source.rate, source.channels, last - first) != (rate, waveform.shape[1], frames)
    or not 0 <= first < last <= source.frames
    or segment.get("source_frames", source.frames) != source.frames
  ):
    raise ValueError("Source recording and frozen clip coordinates disagree")
  # The original exporter compares float64 decoded clip samples against the
  # float32 produced by wav2ipa's source adapters, with no tolerance.
  if not np.array_equal(waveform, source.read(first, last)):
    raise ValueError("Recording slice differs from the frozen clip samples")
  return rate, first, last, source.frames


def verify_clip(
  clip: Path, recording: Path, segment: dict
) -> tuple[int, int, int, int]:
  with sf.SoundFile(recording) as source:
    return verify_open_clip(clip, RecordingAudio(source), segment)
