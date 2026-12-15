"""Pack aligned utterance shards into validated disk-backed CPU probe arrays."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.artifacts import atomic_write_json, sha256_json
from src.config import file_sha256
from src.probes.alignment import CLASS, LEVELS, NUMERIC, rep_key
from src.probes.controls import random_representations
from src.probes.targets import ACOUSTIC_COLUMNS


def packed_size(index: dict, *, store_random: bool) -> int:
  total = 0
  for level, counter in zip(LEVELS, ("frames", "phones"), strict=True):
    count = sum(row[counter] for row in index["index"])
    width = index["matched_dimensions"][level]
    columns = 2 + len(NUMERIC) + len(CLASS) + len(ACOUSTIC_COLUMNS)
    columns += width * (len(index["layers"]) + int(store_random))
    total += 4 * count * columns + 8192 * (6 + len(index["layers"]))
  return total


def pack(
  index_path: Path,
  rows: list[dict],
  output: Path,
  *,
  seed: int,
  store_random: bool = True,
  on_progress=None,
) -> dict:
  index = json.loads(index_path.read_text())
  shards = index["index"]
  if [item["utt_id"] for item in shards] != [row["utt_id"] for row in rows]:
    raise ValueError("Aligned shard order differs from the corpus manifest")
  identity_parts = [file_sha256(index_path), rows, seed]
  if not store_random:
    identity_parts.append("random_on_demand")
  identity = sha256_json(identity_parts)
  receipt = output / "index.json"
  if receipt.is_file():
    report = json.loads(receipt.read_text())
    if report["identity"] != identity:
      raise ValueError("Existing matrix cache belongs to a different alignment")
    for name, digest in report["matrix_sha256"].items():
      if file_sha256(output / name) != digest:
        raise ValueError(f"Matrix fingerprint mismatch: {name}")
    return report
  layers = index["layers"]
  widths = index["matched_dimensions"]
  output.parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(dir=output.parent) as tmp:
    stage = Path(tmp) / "matrices"
    stage.mkdir()
    arrays, label_ids, offsets, totals = {}, {}, {}, {}
    for level, counter in zip(LEVELS, ("frames", "phones"), strict=True):
      n = sum(item[counter] for item in shards)
      totals[level] = n
      offsets[level] = 0
      label_ids[level] = {target: {} for target in CLASS}
      specs = {
        "row_ids": ((n,), np.int32),
        "local_ids": ((n,), np.int32),
        "numeric": ((n, len(NUMERIC)), np.float32),
        "classes": ((n, len(CLASS)), np.int32),
        "acoustic": ((n, len(ACOUSTIC_COLUMNS)), np.float32),
        **{
          f"rep_{rep_key(layer)}": ((n, widths[level]), np.float32) for layer in layers
        },
      }
      if store_random:
        specs["random"] = ((n, widths[level]), np.float32)
      arrays[level] = {
        key: np.lib.format.open_memmap(
          stage / f"{level}_{key}.npy", mode="w+", shape=shape, dtype=dtype
        )
        for key, (shape, dtype) in specs.items()
      }
    for row_index, item in enumerate(shards):
      if on_progress is not None:
        on_progress(stage, row_index)
      if file_sha256(item["path"]) != item["sha256"]:
        raise ValueError(f"Altered aligned shard: {item['utt_id']}")
      with np.load(item["path"], allow_pickle=False) as shard:
        if str(shard["identity"]) != item["identity"]:
          raise ValueError(f"Aligned shard identity mismatch: {item['utt_id']}")
        for level, matrices in arrays.items():
          ids = shard[f"{level}_ids"]
          count = len(ids)
          selection = slice(offsets[level], offsets[level] + count)
          offsets[level] += count
          matrices["row_ids"][selection] = row_index
          matrices["local_ids"][selection] = ids
          matrices["numeric"][selection] = np.column_stack(
            [shard[f"{level}_target_{key}"] for key in NUMERIC]
          )
          for j, key in enumerate(CLASS):
            values = shard[f"{level}_target_{key}"]
            lookup = label_ids[level][key]
            mappings = {
              label: lookup.setdefault(label, len(lookup))
              for label in np.unique(values)
              if label
            }
            matrices["classes"][selection, j] = [
              mappings.get(label, -1) for label in values
            ]
          matrices["acoustic"][selection] = shard[f"{level}_acoustic"]
          for layer in layers:
            name = f"rep_{rep_key(layer)}"
            matrices[name][selection] = shard[f"{level}_{name}"]
          if store_random:
            matrices["random"][selection] = random_representations(
              (count, widths[level]), seed + row_index * 2 + int(level == "phone")
            )
    for level in LEVELS:
      if offsets[level] != totals[level]:
        raise ValueError("Aligned row counts differ from the alignment index")
      for matrix in arrays[level].values():
        matrix.flush()
    report = {
      "identity": identity,
      "alignment_identity": index["identity"],
      "layers": layers,
      "levels": totals,
      "labels": label_ids,
      "widths": widths,
      "store_random": store_random,
      "matrix_sha256": {
        path.name: file_sha256(path) for path in sorted(stage.glob("*.npy"))
      },
    }
    atomic_write_json(stage / "index.json", report)
    stage.rename(output)
  return report


def open_arrays(root: Path, level: str, names: list[str]) -> dict[str, np.ndarray]:
  return {
    key: np.load(root / f"{level}_{key}.npy", mmap_mode="r", allow_pickle=False)
    for key in names
  }


class RandomRows:
  """Regenerate the exact per-utterance matrix used by the reference packer."""

  def __init__(
    self, row_ids: np.ndarray, utterances: int, width: int, seed: int, level: str
  ):
    self.row_ids = row_ids
    self.counts = np.bincount(row_ids, minlength=utterances)
    self.offsets = np.cumsum(self.counts) - self.counts
    self.width = width
    self.seed = seed + int(level == "phone")

  def __getitem__(self, indices: np.ndarray) -> np.ndarray:
    result = np.empty((len(indices), self.width), dtype=np.float32)
    groups = self.row_ids[indices]
    edges = [0, *(np.flatnonzero(np.diff(groups)) + 1), len(indices)]
    for begin, end in zip(edges[:-1], edges[1:], strict=True):
      if begin == end:
        continue
      row = int(groups[begin])
      matrix = random_representations(
        (int(self.counts[row]), self.width), self.seed + row * 2
      )
      result[begin:end] = matrix[indices[begin:end] - self.offsets[row]]
    return result
