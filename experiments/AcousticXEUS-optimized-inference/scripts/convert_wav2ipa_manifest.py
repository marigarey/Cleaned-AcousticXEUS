import argparse
import hashlib
import json
from pathlib import Path

import soundfile as sf

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--prepared-root", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--dataset", default="doreco")
parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
parser.add_argument("--limit", type=int)
args = parser.parse_args()

root = Path(args.prepared_root).resolve()
manifest = json.loads(Path(args.input).read_text())
experiment = json.loads((root / "experiment.json").read_text())
report = json.loads((root / "run_report.json").read_text())

if manifest["split"] != args.split:
  raise ValueError(f"Expected the prepared {args.split} manifest")

original = root / experiment["model_manifests"][args.split]["path"]

if json.loads(original.read_text()) != manifest:
  raise ValueError("Copied manifest differs from the original")

cache = Path(report["cache_directory"])
if not cache.is_absolute():
  cache = root / cache

entries = [
  entry for entry in manifest["entries"]
  if args.dataset == "all"
  or entry["metadata"]["dataset_id"].lower().startswith(
    args.dataset.lower()
  )
]

entries.sort(key=lambda entry: entry["example_id"])

if args.limit is not None:
  entries = entries[:args.limit]

records = []
failures = []

for entry in entries:
  meta = entry["metadata"]
  fingerprint = entry["source_fingerprint"]
  tokens = meta.get("reference_tokens")

  candidates = list((cache / "sources").glob(f"{fingerprint}.*"))

  source = meta.get("timeline", {}).get("source", {})
  if source.get("path"):
    candidates.append(Path(source["path"]))

  audio = None

  for candidate in candidates:
    if not candidate.is_file():
      continue

    if candidate.suffix.lower() not in {".wav", ".flac"}:
      continue

    with candidate.open("rb") as handle:
      digest = hashlib.file_digest(handle, "sha256").hexdigest()

    if digest != fingerprint:
      continue

    info = sf.info(candidate)
    duration = info.frames / info.samplerate

    if abs(duration - meta["duration_seconds"]) > 1 / info.samplerate + 1e-6:
      continue

    audio = candidate.resolve()
    break

  if audio is None:
    failures.append({
      "example_id": entry["example_id"],
      "reason": "Missing verified audio" if audio is None
                else "Missing reference tokens"
    })
    continue

  records.append({
    "utt_id": entry["example_id"],
    "audio_path": str(audio),
    "dataset": meta["dataset_id"],
    "language": meta.get("language") or "unknown",
    "speaker_id": meta.get("speaker_id"),
    "split": args.split,
    "reference_ipa": " ".join(tokens) if tokens else None,
    "duration_sec": duration,
    "reference_type": "wav2ipa_frozen_reference",
    "source_revision": str(meta["dataset_version"]),
    "annotation_provenance": (
      f"wav2ipa frozen {args.split} manifest: " + manifest["fingerprint"]
    ),
    "original_phone_tokens": list(tokens) if tokens else None
  })

output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)

print(f"Selected: {len(entries)}")
print(f"Verified: {len(records)}")
print(f"Failed:   {len(failures)}")
print(f"Labelled: {sum(r['reference_ipa'] is not None for r in records)}")
print(f"Unlabelled: {sum(r['reference_ipa'] is None for r in records)}")

if failures:
  failure_path = output.with_suffix(".failures.json")
  failure_path.write_text(json.dumps(failures, indent=2))
  raise SystemExit(f"Conversion incomplete. See {failure_path}")

if not records:
  raise SystemExit("No matching examples found")

with output.open("w", encoding="utf-8") as handle:
  for record in records:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Saved: {output}")
