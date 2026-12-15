"""Align per-utterance shards on common acoustic-anchor or phone membership."""

from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.artifacts import atomic_savez, atomic_write_json, sha256_json
from src.config import file_sha256
from src.probes import targets
from src.representations.alignment import (
  PhoneInterval,
  align_by_overlap,
  frame_interval_membership,
  layer_grid,
)

LEVELS = ("frame", "phone")
NUMERIC = targets.REGRESSION + targets.VOWEL_FORMANTS
CLASS = targets.CLASSIFICATION


def rep_key(layer: str) -> str:
  return layer.replace(":", "_")


def matched_widths(dimensions: dict[str, int], settings: dict) -> dict[str, int]:
  matched = min(dimensions.values())
  return {
    "frame": min(matched, settings["max_dimension"]),
    "phone": min(
      matched * (2 if settings["pool_std"] else 1), settings["max_dimension"]
    ),
  }


class AlignmentSummary:
  def __init__(self):
    self.counts, self.unsupported, self.unclassifiable = Counter(), Counter(), Counter()
    self.index = []

  def add(self, item: dict, audit: dict) -> None:
    self.index.append(item)
    self.counts.update(audit["counts"])
    self.unsupported.update(audit["unsupported_ipa"])
    self.unclassifiable.update(audit["unclassifiable"])

  def report(self, identity: str, layers: list[str], dims: dict, widths: dict) -> dict:
    return {
      "identity": identity,
      "layers": layers,
      "native_dimensions": dims,
      "matched_dimensions": widths,
      "counts": dict(self.counts),
      "unsupported_ipa": dict(self.unsupported),
      "unclassifiable": dict(self.unclassifiable),
      "index": self.index,
    }


@lru_cache(maxsize=32)
def _projection(source: int, size: int, seed: int) -> np.ndarray:
  matrix = np.random.default_rng(seed).standard_normal((source, size))
  return np.linalg.qr(matrix, mode="reduced")[0].astype(np.float32)


def _reduce(values: np.ndarray, width: int, seed: int) -> np.ndarray:
  if values.shape[1] == width:
    return values.astype(np.float32, copy=False)
  return values @ _projection(values.shape[1], width, seed)


def known_intervals(row: dict) -> tuple[list[PhoneInterval], list[int], int]:
  intervals, ids = [], []
  ordinal = 0
  invalid = 0
  end = 0.0
  for item in row["intervals"]:
    if item["kind"] != "known":
      continue
    start, stop = max(end, item["start_sec"]), item["end_sec"]
    if 0 <= start < stop <= row["duration_sec"] + 1e-9:
      intervals.append(PhoneInterval(item["phone"], start, stop))
      ids.append(ordinal)
      end = stop
    else:
      invalid += 1
    ordinal += 1
  return intervals, ids, invalid


def _means(matrix: np.ndarray) -> np.ndarray:
  valid = np.isfinite(matrix)
  return np.divide(
    np.where(valid, matrix, 0).sum(axis=0, dtype=np.float64),
    valid.sum(axis=0),
    out=np.full(matrix.shape[1], np.nan),
    where=valid.sum(axis=0) > 0,
  )


def _rf_inside(
  centers: np.ndarray, owners: np.ndarray, phones: list[PhoneInterval], width: float
) -> np.ndarray:
  inside = np.zeros(len(centers), dtype=bool)
  for index, item in enumerate(phones):
    inside |= (
      (owners == index)
      & (centers - width / 2 >= item.start_sec - 1e-9)
      & (centers + width / 2 <= item.end_sec + 1e-9)
    )
  return inside


def align_clip(
  row: dict,
  representations: dict[str, np.ndarray],
  metadata: dict,
  acoustic: dict,
  widths: dict[str, int],
  settings: dict,
  seed: int,
) -> tuple[dict, dict]:
  phones, ids, invalid = known_intervals(row)
  duration = row["duration_sec"]
  centers = acoustic["frame_center_seconds"]
  columns = targets.acoustic_columns(acoustic)
  if len(centers) != len(columns) or np.any(
    (centers < 0) | (centers > duration + 1e-9)
  ):
    raise ValueError("Invalid acoustic frame grid")
  owner = frame_interval_membership(centers, phones, duration)
  common = owner >= 0
  coverage = Counter(
    {
      "acoustic_frames": len(centers),
      "frames_outside_known_phones": int((~common).sum()),
      "invalid_known_intervals": invalid,
      "known_phones": len(phones),
      "unknown_or_unscored_intervals": sum(
        p["kind"] != "known" for p in row["intervals"]
      ),
    }
  )
  acoustic_members = [np.flatnonzero(owner == index) for index in range(len(phones))]
  available = np.array([len(indices) > 0 for indices in acoustic_members], dtype=bool)
  coverage["phones_without_acoustic_frames"] = int((~available).sum())
  per_layer = {}
  for layer, values in representations.items():
    if values.ndim != 2 or not len(values):
      raise ValueError(f"Invalid representation matrix: {layer}")
    grid, valid, stride, rf = layer_grid(metadata, layer, len(values), duration)
    if metadata.get("dimensions", {}).get(layer, list(values.shape)) != list(
      values.shape
    ):
      raise ValueError(
        f"Representation dimensions disagree with the shard metadata: {layer}"
      )
    owners = frame_interval_membership(grid, phones, duration)
    finite = np.isfinite(values).all(axis=1)
    contained = _rf_inside(grid, owners, phones, rf)
    usable = valid & finite & (owners >= 0)
    coverage[f"{layer}/frames_invalid_or_padding"] = int((~(valid & finite)).sum())
    coverage[f"{layer}/frames_crossing_phone_edges"] = int((usable & ~contained).sum())
    if settings["require_phone_contained_rf"]:
      usable &= contained
    nearest = align_by_overlap(grid, centers, np.arange(len(grid)))
    eligible = (
      usable[nearest]
      & (owners[nearest] == owner)
      & (np.abs(grid[nearest] - centers) <= stride / 2 + 1e-8)
    )
    coverage[f"{layer}/anchors_missing_valid_match"] = int(
      ((owner >= 0) & ~eligible).sum()
    )
    common &= eligible
    members = [
      np.flatnonzero(usable & (owners == index)) for index in range(len(phones))
    ]
    present = np.array([len(x) > 0 for x in members], dtype=bool)
    coverage[f"{layer}/phones_without_frames"] = int((~present).sum())
    available &= present
    per_layer[layer] = (values, nearest, members)

  features = [targets.phonetic_targets(item.phone) for item in phones]
  unsupported = Counter(
    item.phone for item, f in zip(phones, features, strict=True) if not f["supported"]
  )
  unknown = Counter(
    key for f in features for key in CLASS if key != "boundary" and not f.get(key)
  )
  numeric = {key: np.full(len(centers), np.nan, dtype=np.float32) for key in NUMERIC}
  for idx, key in enumerate(targets.ACOUSTIC_COLUMNS):
    if key in numeric:
      numeric[key] = columns[:, idx].copy()
  vowel = np.array([f.get("manner") == "vowel" for f in features], dtype=bool)
  selected_vowel = np.zeros(len(centers), dtype=bool)
  selected_vowel[owner >= 0] = vowel[owner[owner >= 0]]
  reliability = acoustic["formant_reliability"]
  for idx, key in enumerate(targets.VOWEL_FORMANTS):
    accepted = selected_vowel & (
      reliability[:, idx] >= settings["formant_reliability_min"]
    )
    numeric[key] = np.where(accepted, numeric[f"f{idx + 1}_hz"], np.nan)
  phone_classes = {
    key: np.asarray([f.get(key) or "" for f in features], dtype=str)
    for key in CLASS
    if key != "boundary"
  }
  clipped = np.flatnonzero(common)
  pooled = np.flatnonzero(available)
  edge_window = settings["boundary_tolerance_sec"]
  annotated_edges = [
    right.start_sec
    for left, right in zip(phones[:-1], phones[1:], strict=True)
    if abs(left.end_sec - right.start_sec) < 1e-8
  ]
  boundary = np.full(len(centers), "", dtype="<U8")
  for i, phone in enumerate(phones):
    interior = (
      (owner == i)
      & (centers - phone.start_sec > edge_window)
      & (phone.end_sec - centers > edge_window)
    )
    boundary[interior] = "interior"
  for edge in annotated_edges:
    boundary[(owner >= 0) & (np.abs(centers - edge) <= edge_window)] = "boundary"

  arrays = {
    "frame_ids": clipped,
    "phone_ids": np.asarray(ids, dtype=int)[pooled],
    "frame_timestamps": centers[clipped],
    "frame_acoustic": columns[clipped],
    "phone_acoustic": np.stack(
      [_means(columns[acoustic_members[i]]) for i in pooled]
    ).astype(np.float32)
    if len(pooled)
    else np.empty((0, columns.shape[1]), dtype=np.float32),
    "phone_formant_reliability": np.asarray(
      [_means(reliability[acoustic_members[i]]) for i in pooled]
    ).reshape(-1, 4),
    "phone_voicing_probability": np.asarray(
      [
        _means(acoustic["voicing_probability"][acoustic_members[i], None])[0]
        for i in pooled
      ]
    ),
  }
  for key, values in numeric.items():
    arrays[f"frame_target_{key}"] = values[clipped]
    arrays[f"phone_target_{key}"] = np.asarray(
      [
        phones[i].end_sec - phones[i].start_sec
        if key == "phone_duration_sec"
        else _means(values[acoustic_members[i], None])[0]
        for i in pooled
      ],
      dtype=np.float32,
    )
  for key, values in phone_classes.items():
    arrays[f"frame_target_{key}"] = values[owner[clipped]]
    arrays[f"phone_target_{key}"] = values[pooled]
  arrays["frame_target_boundary"] = boundary[clipped]
  arrays["phone_target_boundary"] = np.full(len(pooled), "", dtype=str)
  for layer, (values, nearest, members) in per_layer.items():
    flat = values[nearest[clipped]]
    spans = []
    for i in pooled:
      matrix = values[members[i]]
      stats = [matrix.mean(axis=0)]
      if settings["pool_std"]:
        stats.append(matrix.std(axis=0))
      spans.append(np.concatenate(stats))
    dim = values.shape[1] * (2 if settings["pool_std"] else 1)
    pooled_values = np.stack(spans) if spans else np.empty((0, dim), dtype=np.float32)
    arrays[f"frame_rep_{rep_key(layer)}"] = _reduce(flat, widths["frame"], seed)
    arrays[f"phone_rep_{rep_key(layer)}"] = _reduce(
      pooled_values, widths["phone"], seed
    )
  coverage.update(
    common_frames=len(clipped),
    common_phones=len(pooled),
    known_frames_lost_to_layer_intersection=int((owner >= 0).sum()) - len(clipped),
    phones_lost_to_intersection=len(phones) - len(pooled),
  )
  for level in LEVELS:
    for key in NUMERIC + CLASS:
      values = arrays[f"{level}_target_{key}"]
      valid = targets.valid_target_mask(values, missing_label="")
      coverage[f"{level}/valid/{key}"] = int(valid.sum())
  return arrays, {
    "counts": dict(coverage),
    "unsupported_ipa": dict(unsupported),
    "unclassifiable": dict(unknown),
  }


def align_shards(
  rows: list[dict],
  rep_index: Path,
  acoustic_index: Path,
  output: Path,
  layers: list[str],
  settings: dict,
  *,
  seed: int,
) -> dict:
  rep_report = json.loads(rep_index.read_text())
  acoustic_report = json.loads(acoustic_index.read_text())
  reps = {item["utt_id"]: item for item in rep_report["index"]}
  acoustics = {item["utt_id"]: item for item in acoustic_report["index"]}
  if reps.keys() != acoustics.keys() or reps.keys() != {row["utt_id"] for row in rows}:
    raise ValueError("Representation, acoustic, and corpus membership mismatch")
  with np.load(reps[rows[0]["utt_id"]]["path"], allow_pickle=False) as shard:
    dims = {
      layer: shard[f"representation__{rep_key(layer)}"].shape[1] for layer in layers
    }
  widths = matched_widths(dims, settings)
  receipt = sha256_json(
    [file_sha256(rep_index), file_sha256(acoustic_index), rows, layers, settings, seed]
  )
  summary = AlignmentSummary()
  for row in rows:
    key = row["utt_id"]
    rep_path, acoustic_path = Path(reps[key]["path"]), Path(acoustics[key]["path"])
    if not acoustic_path.is_absolute():
      acoustic_path = acoustic_path.resolve()
    identity = sha256_json([receipt, file_sha256(rep_path), file_sha256(acoustic_path)])
    destination = output / "shards" / f"{sha256_json(key)}.npz"
    if destination.is_file():
      with np.load(destination, allow_pickle=False) as stored:
        if str(stored["identity"]) != identity:
          raise ValueError(f"Stale aligned shard: {key}")
        audit = json.loads(str(stored["audit"]))
    else:
      with (
        np.load(rep_path, allow_pickle=False) as rep,
        np.load(acoustic_path, allow_pickle=False) as ac,
      ):
        if (str(rep["source_audio_sha256"]), str(ac["source_audio_sha256"])) != (
          row["audio_sha256"],
        ) * 2:
          raise ValueError(f"{key}: feature audio identities disagree")
        if (
          str(rep["extraction_identity"]) != rep_report["extraction_identity"]
          or str(ac["cache_key"]) != acoustics[key]["cache_key"]
        ):
          raise ValueError(f"{key}: input shard identity does not match its index")
        values = {layer: rep[f"representation__{rep_key(layer)}"] for layer in layers}
        if any(values[layer].shape[1] != dims[layer] for layer in layers):
          raise ValueError(f"{key}: a layer changed width across examples")
        arrays, audit = align_clip(
          row, values, json.loads(str(rep["metadata_json"])), ac, widths, settings, seed
        )
      atomic_savez(
        destination,
        **arrays,
        identity=np.asarray(identity),
        audit=np.asarray(json.dumps(audit)),
      )
    summary.add(
      {
        "utt_id": key,
        "path": str(destination.resolve()),
        "sha256": file_sha256(destination),
        "identity": identity,
        "frames": audit["counts"]["common_frames"],
        "phones": audit["counts"]["common_phones"],
      },
      audit,
    )
  report = summary.report(receipt, layers, dims, widths)
  atomic_write_json(output / "aligned.index.json", report)
  return report
