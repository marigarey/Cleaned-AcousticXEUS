"""Construct a provenance-bound, split-isolated DoReCo probe corpus."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from src.artifacts import sha256_json
from src.datasets.manifest import ManifestRecord, audio_sha256, load_manifest
from src.datasets.partial_reference import inspect_archived_supervision, read_rows
from src.diagnostics.context_audio import verified_target

PARTITIONS = ("train", "validation", "test")


def _audio(manifest: Path, record: ManifestRecord) -> Path:
  return (manifest.parent / Path(record.audio_path).expanduser()).resolve()


def _decoded_hash(path: Path) -> str:
  """Group native PCM-equivalent clip duplicates across different containers."""
  signal, rate = sf.read(path, dtype="float64", always_2d=True)
  if not len(signal) or not np.isfinite(signal).all():
    raise ValueError(f"Invalid audio: {path}")
  # Compare the same rescaled samples used for PCM16-compatible spans.
  pcm = np.rint(signal * 32768).astype("<i8")
  digest = hashlib.sha256(f"{rate}:{signal.shape}:".encode())
  digest.update(pcm.tobytes())
  return digest.hexdigest()


def resolve_sources(recipe: dict, base: Path) -> list[dict]:
  sources = []
  for source in recipe["sources"]:
    if source["kind"] not in {"archive", "recovered", "protect"}:
      raise ValueError(f"Unknown probe corpus source kind: {source['kind']}")
    fields = (
      ("manifest", "lineage", "partial", "frozen_parent")
      if source["kind"] == "recovered"
      else ("manifest", "supervision")
    )
    paths = {key: (base / Path(source[key]).expanduser()).resolve() for key in fields}
    hashes = {key: audio_sha256(path) for key, path in paths.items()}
    if "sha256" in source:
      for key, expected in source["sha256"].items():
        if hashes.get(key) != expected:
          raise ValueError(f"{source['kind']} input {key} fingerprint mismatch")
    sources.append({**source, **paths, "input_sha256": hashes})
  return sources


def _row(
  record: ManifestRecord,
  verified: dict,
  source: dict,
  *,
  native_start: int,
  native_end: int,
  intervals: list[dict],
  parent: str,
) -> dict:
  speaker = record.speaker_id
  reliable = (
    source.get("speaker_reliable", True)
    and bool(speaker)
    and speaker.casefold() not in {"unknown", "none", "na", "n/a"}
  )
  return {
    "utt_id": record.utt_id,
    "audio_sha256": record.audio_sha256,
    "decoded_pcm_fingerprint": _decoded_hash(Path(record.audio_path)),
    "recording_id": verified["recording_id"],
    "source_recording_sha256": verified["source_recording_sha256"],
    "source_annotation_sha256": verified["source_annotation_sha256"],
    "wav2ipa_manifest_fingerprint": verified["wav2ipa_manifest_fingerprint"],
    "wav2ipa_supervision_ref": verified.get("supervision_ref"),
    "wav2ipa_mapping_version": verified["supervision"]["harmonized_labels"].get(
      "mapping_version"
    ),
    "speaker_id": speaker,
    "speaker_reliable": bool(reliable),
    "language": record.language,
    "parent_utt_id": parent,
    "source_start_sample": native_start,
    "source_end_sample": native_end,
    "source_sample_rate": verified["sample_rate"],
    "duration_sec": record.duration_sec,
    "parent_duration_sec": verified["duration_sec"],
    "intervals": intervals,
    "archived_interval_categories": [
      item["label"]["category"]
      for item in verified["supervision"]["harmonized_labels"]["phones"]
    ]
    if source["kind"] == "archive"
    else None,
    "requested_partition": "test"
    if source["kind"] in {"recovered", "protect"}
    else source.get("partition", "auto"),
    "source_kind": source["kind"],
    "input_sha256": source["input_sha256"],
    "annotation_provenance": record.annotation_provenance,
  }


def _source_rows(source: dict):
  manifest = source["manifest"]
  records = load_manifest(manifest, validate_paths=False)
  digest = source["input_sha256"]["manifest"]
  languages = source.get("languages")
  if source["kind"] == "recovered":
    lineage = read_rows(source["lineage"])
    partial = read_rows(source["partial"])
    parents = {
      r.utt_id: r for r in load_manifest(source["frozen_parent"], validate_paths=False)
    }
    if lineage.keys() != {r.utt_id for r in records}:
      raise ValueError("Recovered manifest and span lineage membership disagree")
    for r in records:
      if languages and r.language not in languages:
        continue
      link = lineage[r.utt_id]
      parent = parents[link["parent_utt_id"]]
      verified = partial[parent.utt_id]
      path = _audio(manifest, r)
      target = verified_target(
        r,
        path,
        link,
        parent,
        _audio(source["frozen_parent"], parent),
        verified,
        source["input_sha256"]["frozen_parent"],
      )
      offset = target.start / target.native_rate
      duration = (target.stop - target.start) / target.native_rate
      intervals = [
        {
          **item,
          "start_sec": max(0.0, item["start_sec"] - offset),
          "end_sec": min(duration, item["end_sec"] - offset),
        }
        for item in link["phone_intervals_in_parent_sec"]
      ]
      r = replace(r, audio_path=str(path))
      yield (
        r,
        _row(
          r,
          verified,
          source,
          native_start=link["source_start_sample"],
          native_end=link["source_end_sample"],
          intervals=intervals,
          parent=parent.utt_id,
        ),
      )
    return
  archived = read_rows(source["supervision"])
  if archived.keys() != {r.utt_id for r in records}:
    raise ValueError("The archived export must cover its entire input manifest")
  if len({a["wav2ipa_manifest_fingerprint"] for a in archived.values()}) != 1:
    raise ValueError("Mixed wav2ipa manifest identities in the same archive")
  for r in records:
    if languages and r.language not in languages and source["kind"] != "protect":
      continue
    r = replace(r, audio_path=str(_audio(manifest, r)))
    verified, intervals = inspect_archived_supervision(r, digest, archived[r.utt_id])
    r = replace(
      r,
      audio_sha256=verified["audio_sha256"],
      duration_sec=verified["duration_sec"],
      recording_id=verified["recording_id"],
    )
    yield (
      r,
      _row(
        r,
        verified,
        source,
        native_start=verified["source_start_sample"],
        native_end=verified["source_end_sample"],
        intervals=[asdict(i) for i in intervals],
        parent=r.utt_id,
      ),
    )


def isolate(
  rows: list[dict],
  *,
  seed: int,
  language_disjoint: bool,
  validation_fraction: float,
  test_fraction: float,
) -> list[str]:
  """Assign whole connected components, including protected benchmark aliases."""
  if not (
    validation_fraction > 0
    and test_fraction > 0
    and validation_fraction + test_fraction < 1
  ):
    raise ValueError("Invalid probe split fractions")
  parents = list(range(len(rows)))

  def root(index: int) -> int:
    while index != parents[index]:
      parents[index] = parents[parents[index]]
      index = parents[index]
    return index

  aliases = {}
  for i, row in enumerate(rows):
    keys = [
      (k, row[k])
      for k in (
        "recording_id",
        "source_recording_sha256",
        "audio_sha256",
        "decoded_pcm_fingerprint",
      )
    ]
    if not all(value for _, value in keys):
      raise ValueError(
        "Every probe row requires verified recording and audio identities"
      )
    if row["speaker_reliable"]:
      keys.append(("speaker", row["speaker_id"]))
    if language_disjoint:
      if row["language"] in {None, "", "unknown"}:
        raise ValueError("Language-disjoint evaluation requires known language IDs")
      keys.append(("language", row["language"]))
    for key in keys:
      j = aliases.setdefault(key, i)
      parents[root(i)] = root(j)
  groups = defaultdict(list)
  for i in range(len(rows)):
    groups[root(i)].append(i)
  result = [""] * len(rows)
  for indexes in groups.values():
    requests = {rows[i]["requested_partition"] for i in indexes} - {"auto"}
    if not requests <= set(PARTITIONS) or len(requests) > 1:
      samples = [rows[i]["utt_id"] for i in indexes[:5]]
      raise ValueError(
        "Partition conflict among linked recording/speaker/audio/language "
        f"identities: {samples}"
      )
    if requests:
      split = next(iter(requests))
    else:
      identity = sorted({rows[i]["source_recording_sha256"] for i in indexes})
      draw = int(sha256_json([seed, identity])[:16], 16) / 2**64
      split = (
        "test"
        if draw < test_fraction
        else "validation"
        if draw < test_fraction + validation_fraction
        else "train"
      )
    for i in indexes:
      result[i] = split
  return result


def build(
  sources: list[dict],
  settings: dict,
  *,
  seed: int,
  language_disjoint: bool,
  pilot_recordings: int | None,
  pilot_clips_per_recording: int | None = None,
) -> tuple[list[ManifestRecord], list[dict], dict[str, Any]]:
  protected_hashes = {
    s["input_sha256"]["manifest"] for s in sources if s["kind"] == "protect"
  }
  for source in sources:
    if (
      source["kind"] == "recovered"
      and source["input_sha256"]["frozen_parent"] not in protected_hashes
    ):
      raise ValueError(
        "Supply a protect source covering the entire frozen parent manifest"
      )
  gathered = [(r, row) for source in sources for r, row in _source_rows(source)]
  proposed = [row for _, row in gathered]
  assigned = isolate(
    proposed,
    seed=seed,
    language_disjoint=language_disjoint,
    validation_fraction=settings["validation_fraction"],
    test_fraction=settings["test_fraction"],
  )
  candidates = {partition: [] for partition in PARTITIONS}
  seen = set()
  skipped = Counter()
  for (record, row), partition in zip(gathered, assigned, strict=True):
    if row["source_kind"] == "protect":
      skipped["protected_identity_rows"] += 1
      continue
    if row["utt_id"] in seen:
      raise ValueError(f"Duplicate supervised example ID: {row['utt_id']}")
    seen.add(row["utt_id"])
    if not any(
      i["kind"] == "known" and i["end_sec"] > i["start_sec"] for i in row["intervals"]
    ):
      skipped["no_known_phone"] += 1
      continue
    candidates[partition].append(
      (replace(record, split=partition), {**row, "partition": partition})
    )
  result = []
  coverage = {}
  for partition, items in candidates.items():
    if pilot_recordings is not None:
      recordings = {row["source_recording_sha256"] for _, row in items}
      chosen = set(
        sorted(recordings, key=lambda key: sha256_json([seed, partition, key]))[
          :pilot_recordings
        ]
      )
      items = [item for item in items if item[1]["source_recording_sha256"] in chosen]
      if pilot_clips_per_recording is not None:
        per_recording = Counter()
        capped = []
        for item in sorted(items, key=lambda item: sha256_json([seed, item[0].utt_id])):
          key = item[1]["source_recording_sha256"]
          if per_recording[key] < pilot_clips_per_recording:
            capped.append(item)
            per_recording[key] += 1
        items = capped
    if not items:
      raise ValueError(
        f"Probe {partition} partition is empty after isolation. "
        "Supply more independent recordings."
      )
    result.extend(sorted(items, key=lambda item: item[0].utt_id))
    coverage[partition] = {
      "clips": len(items),
      "recordings": len({row["source_recording_sha256"] for _, row in items}),
      "languages": sorted({row["language"] for _, row in items}),
      "unreliable_or_missing_speaker_clips": sum(
        not row["speaker_reliable"] for _, row in items
      ),
      "annotations": dict(
        Counter(i["kind"] for _, row in items for i in row["intervals"])
      ),
    }
  records, rows = zip(*result, strict=True)
  return (
    list(records),
    list(rows),
    {
      "coverage": coverage,
      "excluded": dict(skipped),
      "language_disjoint": language_disjoint,
      "pilot_recordings": pilot_recordings,
      "pilot_clips_per_recording": pilot_clips_per_recording,
    },
  )
