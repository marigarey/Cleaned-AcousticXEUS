"""Generate a small deterministic exporter benchmark using wav2ipa's real cache."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from urllib.parse import quote
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import soundfile as sf


def main() -> None:
  from src.datasets.model_manifest import (
    ModelExampleEntry,
    ModelManifest,
    save_model_manifest,
  )
  from src.preprocessing.aggregation import AggregationConfig, AggregationSchema
  from src.preprocessing.cache import ArtifactCache, ArtifactRef

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output", type=Path)
  parser.add_argument("--recordings", type=int, default=12)
  parser.add_argument("--examples-per-recording", type=int, default=50)
  parser.add_argument("--rows-per-recording", type=int, default=4000)
  args = parser.parse_args()
  if min(args.recordings, args.examples_per_recording, args.rows_per_recording) < 1:
    parser.error("Use positive benchmark sizes")
  root = args.output.resolve()
  root.mkdir()
  (root / "recordings").mkdir()
  (root / "clips").mkdir()
  archive = root / "source.zip"
  raw = io.StringIO()
  writer = csv.writer(raw)
  writer.writerow(["file", "speaker", "ref", "start", "end", "ph", "ph_ID"])
  rng = np.random.default_rng(41)
  supervision = ArtifactCache(root / "cache")
  examples, frozen = [], []
  rate, step, phones = 16_000, 160, 16
  count = args.examples_per_recording
  rows = max(args.rows_per_recording, count * phones + 1)
  for index in range(args.recordings):
    name = f"doreco_fixture_{index:03d}"
    recording = root / "recordings" / f"{name}.flac"
    waveform = rng.integers(-4096, 4096, size=rows * step, dtype=np.int16)
    sf.write(recording, waveform, rate, subtype="PCM_16")
    recording_hash = hashlib.sha256(recording.read_bytes()).hexdigest()
    # Reverse tier order to exercise pre-sorting. Example order is independent.
    for position in reversed(range(rows)):
      reference, within = divmod(position, phones)
      label = "a" if within % 3 else "<unk>"
      writer.writerow(
        [
          name,
          "speaker",
          reference,
          position / 100,
          (position + 1) / 100,
          label,
          position,
        ]
      )
    for number in range(count):
      first, last = number * phones * step, (number + 1) * phones * step
      ident = f"doreco:{name}:{quote(f'speaker:{number}', safe='')}"
      clip = root / "clips" / f"{index}-{number}.wav"
      sf.write(
        clip, waveform[first:last].astype(np.float32) / 32768, rate, subtype="FLOAT"
      )
      clip_hash = hashlib.sha256(clip.read_bytes()).hexdigest()
      bounds = {
        "start_seconds": first / rate,
        "end_seconds": last / rate,
        "start_sample": first,
        "end_sample": last,
        "source_sample_rate": rate,
        "source_frames": len(waveform),
        "parent_recording_id": f"doreco:{name}",
      }
      metadata = {
        "dataset_id": "doreco",
        "dataset_version": "fixture",
        "recording_id": f"doreco:{name}",
        "reference_tokens": None,
        "duration_seconds": (last - first) / rate,
        "language": "toy",
        "speaker_id": "speaker",
        "provenance": {
          "segment": bounds,
          "utterance_ref": str(number),
          "source_recording_sha256": recording_hash,
        },
      }
      annotations, original = [], []
      for within in range(phones):
        position = number * phones + within
        label = "a" if within % 3 else "<unk>"
        annotations.append(
          {
            "label": label,
            "start_seconds": within / 100,
            "end_seconds": (within + 1) / 100,
          }
        )
        original.append(
          {
            "annotation_id": str(position),
            "speaker": "speaker",
            "original": label,
            "start_seconds": position / 100,
            "end_seconds": (position + 1) / 100,
          }
        )
      if number % 2 == 0:
        metadata["provenance"]["source_phones"] = original
      target = {
        "example_id": ident,
        "recording_id": metadata["recording_id"],
        "source_duration_seconds": metadata["duration_seconds"],
        "phone_annotations": {"annotations": annotations},
      }
      ref = supervision.get(
        "supervision", {"fixture_example": ident}, lambda target=target: ({}, target)
      ).ref
      examples.append((ident, clip_hash, ref, metadata))
      frozen.append(
        {
          "utt_id": ident,
          "dataset": "doreco",
          "split": "train",
          "audio_path": str(clip),
          "reference_ipa": None,
        }
      )
  with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
    bundle.writestr("fixture_ph.csv", raw.getvalue())
  sha = hashlib.sha256(archive.read_bytes()).hexdigest()
  placeholder = ArtifactRef("aggregated", "0" * 64, "0" * 64)
  manifest = ModelManifest(
    AggregationSchema(("f0_hz",), "0" * 64, None, AggregationConfig(tracks=("f0_hz",))),
    tuple(
      ModelExampleEntry(
        ident,
        audio,
        1,
        placeholder,
        ref,
        {
          **meta,
          "dataset_provenance": {"annotation_sha256": sha},
        },
      )
      for ident, audio, ref, meta in sorted(examples)
    ),
    "1" * 64,
    3,
    "2" * 64,
    "train",
  )
  rng.shuffle(frozen)
  save_model_manifest(root / "prepared.json", manifest)
  (root / "frozen.jsonl").write_text("".join(json.dumps(row) + "\n" for row in frozen))


if __name__ == "__main__":
  main()
