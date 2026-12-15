"""Require exact experimental equivalence of reference and compact probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.config import file_sha256, load_toml
from src.probes.alignment import LEVELS
from src.probes.matrices import RandomRows, open_arrays


def _read(path: Path) -> dict:
  return json.loads(path.read_text())


def _arrays(left: Path, right: Path, *, ignored: set[str]) -> int:
  with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
    keys = set(a.files) - ignored
    if keys != set(b.files) - ignored:
      raise ValueError(f"Array membership differs for {left.name}")
    for name in sorted(keys):
      first, second = a[name], b[name]
      if first.dtype != second.dtype:
        raise ValueError(f"Array precision differs for {left.name}/{name}")
      np.testing.assert_array_equal(first, second, err_msg=f"{left.name}/{name}")
  return len(keys)


def _corpus_fingerprints(root: Path) -> tuple[str, str]:
  identity = _read(root / "identity.json")
  reused = identity.get("reused_corpus")
  location = Path(reused["path"]) if reused else root
  receipt = _read(location / "corpus_report.json")
  actual = (
    file_sha256(location / "corpus.jsonl"),
    file_sha256(location / "annotations.jsonl"),
  )
  if actual != (receipt["manifest_sha256"], receipt["annotations_sha256"]):
    raise ValueError(f"Altered corpus: {location}")
  return actual


def compare(reference: Path, compact: Path, *, seed: int) -> dict:
  if _corpus_fingerprints(reference) != _corpus_fingerprints(compact):
    raise ValueError("Corpus membership or annotation bytes differ")
  a, b = [_read(root / "aligned/aligned.index.json") for root in (reference, compact)]
  excluded = {"index", "identity"}
  if {k: v for k, v in a.items() if k not in excluded} != {
    k: v for k, v in b.items() if k not in excluded
  }:
    raise ValueError("Alignment coverage, configured layers or widths differ")
  arrays = 0
  members = ("utt_id", "frames", "phones")
  for left, right in zip(a["index"], b["index"], strict=True):
    if any(left[key] != right[key] for key in members):
      raise ValueError("Aligned utterance membership differs")
    for entry in (left, right):
      if file_sha256(entry["path"]) != entry["sha256"]:
        raise ValueError(f"Corrupt aligned shard: {entry['utt_id']}")
    arrays += _arrays(
      Path(left["path"]), Path(right["path"]), ignored={"identity", "audit", "logits"}
    )
    with (
      np.load(left["path"], allow_pickle=False) as x,
      np.load(right["path"], allow_pickle=False) as y,
    ):
      if json.loads(str(x["audit"])) != json.loads(str(y["audit"])):
        raise ValueError(f"Per-utterance coverage differs: {left['utt_id']}")
  random_rows = 0
  for level in LEVELS:
    data = open_arrays(reference / "matrices", level, ["random", "row_ids"])
    random = RandomRows(
      data["row_ids"], len(a["index"]), data["random"].shape[1], seed, level
    )
    for first in range(0, len(data["random"]), 4096):
      ids = np.arange(first, min(first + 4096, len(data["random"])))
      np.testing.assert_array_equal(data["random"][ids], random[ids])
      random_rows += len(ids)
  fits = [_read(root / "fit/index.json")["probes"] for root in (reference, compact)]
  predictions = 0
  for level, targets in fits[0].items():
    if targets.keys() != fits[1][level].keys():
      raise ValueError("Probe targets differ")
    for name, left in targets.items():
      right = fits[1][level][name]
      if {k: v for k, v in left.items() if k != "predictions_sha256"} != {
        k: v for k, v in right.items() if k != "predictions_sha256"
      }:
        raise ValueError(
          f"Probe metrics, controls or paired effects differ: {level}/{name}"
        )
      if left["status"] == "complete":
        paths = [
          root / "fit" / level / name / "predictions.npz"
          for root in (reference, compact)
        ]
        if any(
          file_sha256(path) != rep["predictions_sha256"]
          for path, rep in zip(paths, (left, right), strict=True)
        ):
          raise ValueError(f"Corrupt predictions: {level}/{name}")
        _arrays(*paths, ignored=set())
        predictions += 1
  if _read(reference / "reports/phone_errors.json") != _read(
    compact / "reports/phone_errors.json"
  ):
    raise ValueError("Phone-error diagnostics differ")
  return {
    "exact": True,
    "utterances": len(a["index"]),
    "aligned_arrays": arrays,
    "random_rows": random_rows,
    "prediction_sets": predictions,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reference", type=Path, required=True)
  parser.add_argument("--compact", type=Path, required=True)
  parser.add_argument("--config", type=Path, default=Path("configs/phase2/probes.toml"))
  args = parser.parse_args()
  print(
    json.dumps(
      compare(
        args.reference, args.compact, seed=load_toml(args.config)["experiment"]["seed"]
      ),
      indent=2,
    )
  )


if __name__ == "__main__":
  main()
