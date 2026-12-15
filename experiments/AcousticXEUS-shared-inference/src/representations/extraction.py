"""Sharded extraction of frozen PhoneticXEUS representations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.artifacts import atomic_savez, atomic_write_json, sha256_json
from src.audio import load_audio
from src.config import configure_caches, load_config
from src.datasets.manifest import audio_sha256, load_manifest
from src.models.phoneticxeus import recognizer_from_config


def extract_clip(
  recognizer, audio, layers: tuple[str, ...], *, verify_logits: bool, utt_id: str
):
  representations, logits, metadata = recognizer.extract_representations(
    audio.samples, audio.sample_rate, layers=layers
  )
  if verify_logits and not np.array_equal(
    logits, recognizer.frame_logits(audio.samples, audio.sample_rate)
  ):
    raise RuntimeError(f"Representation extraction changed logits for {utt_id}")
  return representations, logits, metadata


def estimate_storage(
  durations: list[float],
  layers: int,
  dimension: int,
  stride_seconds: float,
  bytes_per_value: int = 4,
) -> int:
  frames = sum(int(np.ceil(duration / stride_seconds)) for duration in durations)
  return frames * layers * dimension * bytes_per_value


def extract_manifest(
  manifest: str | Path,
  output: str | Path,
  config: dict[str, Any],
  *,
  layers: tuple[str, ...],
  resume: bool = True,
  smoke_limit: int | None = None,
  verify_logits_examples: int | None = None,
  verify_checkpoint: bool = False,
) -> dict[str, Any]:
  records = load_manifest(manifest)
  if smoke_limit is not None:
    records = records[:smoke_limit]
  root = Path(output)
  root.mkdir(parents=True, exist_ok=True)
  recognizer = recognizer_from_config(config)
  if verify_checkpoint:
    recognizer.verify_checkpoint()
  model = recognizer.metadata.to_dict()
  manifest_hash = audio_sha256(manifest)
  identity = sha256_json(
    {
      "model": model,
      "layers": layers,
      "manifest_sha256": manifest_hash,
      "checkpoint_verified": verify_checkpoint,
      "verify_logits_examples": verify_logits_examples,
    }
  )
  index, extracted, resumed = [], 0, 0
  for number, record in enumerate(records):
    path = Path(manifest).resolve().parent / Path(record.audio_path).expanduser()
    source_hash = audio_sha256(path)
    if record.audio_sha256 is not None and record.audio_sha256 != source_hash:
      raise ValueError(f"{record.utt_id}: representation input fingerprint mismatch")
    # Hash the ID so a source namespace cannot act as a filesystem path.
    destination = root / "shards" / f"{sha256_json(record.utt_id)}.npz"
    if resume and destination.is_file():
      with np.load(destination, allow_pickle=False) as archive:
        if (
          str(archive["extraction_identity"]) == identity
          and str(archive["source_audio_sha256"]) == source_hash
        ):
          index.append(
            {
              "utt_id": record.utt_id,
              "path": str(destination.resolve()),
              "source_audio_sha256": source_hash,
            }
          )
          resumed += 1
          continue
    audio = load_audio(path, 16_000)
    representations, logits, metadata = extract_clip(
      recognizer,
      audio,
      layers,
      utt_id=record.utt_id,
      verify_logits=verify_logits_examples is None or number < verify_logits_examples,
    )
    arrays = {
      f"representation__{name.replace(':', '_')}": value
      for name, value in representations.items()
    }
    atomic_savez(
      destination,
      **arrays,
      logits=logits,
      metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
      extraction_identity=np.asarray(identity),
      source_audio_sha256=np.asarray(source_hash),
    )
    index.append(
      {
        "utt_id": record.utt_id,
        "path": str(destination.resolve()),
        "source_audio_sha256": source_hash,
      }
    )
    extracted += 1
  report = {
    "extraction_identity": identity,
    "layers": list(layers),
    "utterances": len(records),
    "extracted": extracted,
    "resumed": resumed,
    "model": model,
    "manifest_sha256": manifest_hash,
    "index": index,
  }
  atomic_write_json(root / "representations.index.json", report)
  return report


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--manifest", required=True)
  parser.add_argument("--config", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--layer", action="append", dest="layers")
  parser.add_argument("--smoke-limit", type=int)
  parser.add_argument("--no-resume", action="store_true")
  parser.add_argument("--estimate-only", action="store_true")
  args = parser.parse_args()
  config = load_config(args.config)
  configure_caches(config)
  layers = tuple(
    args.layers
    or ["input_acoustic", "interctc:4", "interctc:8", "interctc:12", "final"]
  )
  if args.estimate_only:
    records = load_manifest(args.manifest, validate_paths=False)
    estimated = estimate_storage(
      [record.duration_sec or 0.0 for record in records], len(layers), 1024, 0.02
    )
    print(
      json.dumps(
        {
          "estimated_bytes_fp32": estimated,
          "assumptions": {"dimension": 1024, "stride_sec": 0.02},
        }
      )
    )
    return
  report = extract_manifest(
    args.manifest,
    args.output,
    config,
    layers=layers,
    resume=not args.no_resume,
    smoke_limit=args.smoke_limit,
  )
  print(
    json.dumps(
      {key: value for key, value in report.items() if key != "index"}, indent=2
    )
  )


if __name__ == "__main__":
  main()
