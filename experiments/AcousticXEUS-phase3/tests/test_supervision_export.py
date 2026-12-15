import csv
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import quote
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf

from scripts.export_wav2ipa_supervision import key

EXPORTER = Path(__file__).resolve().parents[1] / "scripts/export_wav2ipa_supervision.py"


def _sha(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def export_fixture(tmp_path):
  # Spawned processes use the same cache interface, with fixture headers as JSON.
  package = tmp_path / "wav2ipa" / "src"
  (package / "datasets").mkdir(parents=True)
  (package / "preprocessing").mkdir()
  (package / "datasets/model_manifest.py").write_text(
    """import json
from pathlib import Path
from types import SimpleNamespace

def load_model_manifest(path):
  data = json.loads(Path(path).read_text())
  entries = []
  for row in data["entries"]:
    ref = dict(row["supervision"])
    row["supervision"] = SimpleNamespace(to_dict=lambda ref=ref: ref)
    entries.append(SimpleNamespace(**row))
  return SimpleNamespace(
    split="train", fingerprint="prepared-fingerprint", entries=entries
  )
"""
  )
  (package / "preprocessing/cache.py").write_text(
    """import json
import os
from pathlib import Path
from time import sleep

class ArtifactRef:
  def __init__(self, key):
    self.key = key

class ArtifactCache:
  def __init__(self, root, policy):
    self.root = Path(root)

  def read_metadata(self, ref):
    sleep(float(os.environ.get("AX_EXPORT_FIXTURE_DELAY", "0")))
    path = self.root / (ref.key + ".json")
    return json.loads(path.read_text())
"""
  )
  recording_root = tmp_path / "recordings"
  recording_root.mkdir()
  cache = tmp_path / "cache"
  cache.mkdir()
  archive = tmp_path / "tiers.zip"
  buffer = io.StringIO()
  writer = csv.writer(buffer)
  writer.writerow(["file", "speaker", "ref", "start", "end", "ph", "ph_ID"])
  fixture_entries = []
  for group in range(3):
    name = f"recording{group}"
    recording = recording_root / (name + ".flac")
    rate = 8000
    waveform = np.arange(960, dtype=np.int16) + 100 * group
    sf.write(recording, waveform, rate)
    recording_sha = _sha(recording)
    for number in (2, 1, 0):
      ref = f"ref{number}"
      first = number * 320
      last = first + 320
      phone_id = str(number)
      writer.writerow([name, "speaker", ref, first / rate, last / rate, "ɑ", phone_id])
      ident = f"doreco:{name}:{quote(f'speaker:{ref}', safe='')}"
      clip = tmp_path / f"{name}-{number}.wav"
      sf.write(clip, waveform[first:last], rate)
      segment = {
        "parent_recording_id": f"doreco:{name}",
        "start_seconds": first / rate,
        "end_seconds": last / rate,
        "start_sample": first,
        "end_sample": last,
        "source_sample_rate": rate,
        "source_frames": len(waveform),
      }
      provenance = {
        "utterance_ref": ref,
        "segment": segment,
        "source_recording_sha256": recording_sha,
      }
      if number % 2:
        provenance["source_phones"] = [
          {
            "annotation_id": phone_id,
            "speaker": "speaker",
            "original": "ɑ",
            "start_seconds": first / rate,
            "end_seconds": last / rate,
          }
        ]
      metadata = {
        "provenance": provenance,
        "recording_id": f"doreco:{name}",
        "duration_seconds": 0.04,
        "dataset_id": "doreco",
        "dataset_version": "fixture",
        "language": "test",
        "speaker_id": "speaker",
        "reference_tokens": None,
      }
      artifact = f"{group}-{number}"
      (cache / (artifact + ".json")).write_text(
        json.dumps(
          {
            "example_id": ident,
            "recording_id": f"doreco:{name}",
            "source_duration_seconds": 0.04,
            "phone_annotations": {
              "annotations": [{"label": "ɑ", "start_seconds": 0, "end_seconds": 0.04}]
            },
          }
        )
      )
      fixture_entries.append(
        (
          group,
          number,
          clip,
          {
            "example_id": ident,
            "metadata": metadata,
            "supervision": {"key": artifact},
            "source_fingerprint": _sha(clip),
          },
        )
      )
  with ZipFile(archive, "w") as bundle:
    bundle.writestr("trimmed_ph.csv", buffer.getvalue())
  frozen = tmp_path / "frozen.jsonl"
  prepared = tmp_path / "prepared.json"
  entries = []
  records = []
  for _, _, clip, entry in sorted(
    fixture_entries, key=lambda item: (-item[1], item[0])
  ):
    entry["metadata"]["dataset_provenance"] = {"annotation_sha256": _sha(archive)}
    entries.append(entry)
    records.append(
      {
        "utt_id": entry["example_id"],
        "dataset": "doreco",
        "split": "train",
        "audio_path": clip.name,
        "reference_ipa": None,
      }
    )
  archive_location = tmp_path / "manifests"
  archive_location.mkdir()
  archived_frozen = archive_location / "frozen.jsonl"
  archived_frozen.write_text("".join(json.dumps(row) + "\n" for row in records))
  frozen.symlink_to(archived_frozen)
  prepared.write_text(json.dumps({"entries": entries}))
  command = [
    sys.executable,
    str(EXPORTER),
    "--frozen-manifest",
    str(frozen),
    "--wav2ipa-manifest",
    str(prepared),
    "--cache",
    str(cache),
    "--source-recordings",
    str(recording_root),
    "--source-annotations",
    str(archive),
    "--split",
    "train",
    "--include-all",
    "--progress-every",
    ".1",
  ]
  environment = {**os.environ, "PYTHONPATH": str(package.parent)}
  return command, environment, records, prepared, archive


def _run(fixture, output, *options, check=True):
  command, environment, *_ = fixture
  return subprocess.run(
    [*command, "--output", str(output), *options],
    env=environment,
    capture_output=True,
    text=True,
    check=check,
    timeout=30,
  )


def test_parallel_determinism_progress_and_benchmark_isolation(
  tmp_path, export_fixture
):
  serial, parallel = tmp_path / "serial.jsonl", tmp_path / "parallel.jsonl"
  _run(export_fixture, serial, "--workers", "1", "--waveform-cache-mib", "0")
  result = _run(export_fixture, parallel, "--workers", "3")
  assert serial.read_bytes() == parallel.read_bytes()
  ids = [json.loads(line)["utt_id"] for line in parallel.read_text().splitlines()]
  assert ids == [row["utt_id"] for row in export_fixture[2]]
  complete = json.loads(result.stderr.splitlines()[-1])
  assert complete["completed_recording_groups"] == 3
  assert complete["completed_examples"] == 9 and complete["failed_examples"] == 0
  assert set(complete["phase_seconds"]) == {
    "annotation_lookup",
    "hashing",
    "audio_verification",
    "metadata_access",
    "serialization",
  }
  profile, unused = tmp_path / "profile.json", tmp_path / "unpublished.jsonl"
  _run(
    export_fixture,
    unused,
    "--workers",
    "2",
    "--benchmark-limit",
    "2",
    "--profile",
    str(profile),
  )
  report = json.loads(profile.read_text())
  assert report["completed_examples"] == report["completed_recording_groups"] == 2
  assert report["benchmark"] and not report["published"] and not unused.exists()


def test_sigint_preserves_recording_shards_and_resume(tmp_path, export_fixture):
  command, environment, *_ = export_fixture
  shards, output = tmp_path / "work", tmp_path / "final.jsonl"
  with subprocess.Popen(
    [*command, "--output", str(output), "--shard-dir", str(shards)],
    env={**environment, "AX_EXPORT_FIXTURE_DELAY": "0.25"},
    stdout=subprocess.DEVNULL,
    stderr=subprocess.PIPE,
  ) as process:
    deadline = monotonic() + 15
    first = shards / "recordings" / key("recording0") / "receipt.json"
    while not first.is_file() and process.poll() is None and monotonic() < deadline:
      sleep(0.02)
    process.send_signal(signal.SIGINT)
    _, stderr = process.communicate(timeout=10)
  assert first.is_file() and not output.exists(), stderr.decode()
  assert b'"event": "interrupted"' in stderr
  partial = shards / "recordings" / ".pending-simulated"
  partial.mkdir()
  (partial / "rows.jsonl").write_text("unfinished")
  result = _run(
    export_fixture, output, "--shard-dir", str(shards), "--resume", "--workers", "2"
  )
  summary = json.loads(result.stderr.splitlines()[-1])
  assert 0 < summary["resumed_examples"] < 9
  assert len(output.read_text().splitlines()) == 9


@pytest.mark.parametrize(
  ("damage", "message"),
  [
    ("receipt", "incomplete published recording shard"),
    ("rows", "corrupted recording shard"),
    ("clip", "Frozen clip bytes differ"),
    ("archive", "missing original annotation ZIP"),
    ("manifest", "Resume requires matching manifests"),
  ],
)
def test_resume_rejects_corrupted_inputs_and_shards(
  tmp_path, export_fixture, damage, message
):
  shards = tmp_path / "work"
  _run(export_fixture, tmp_path / "first.jsonl", "--shard-dir", str(shards))
  group = shards / "recordings" / key("recording0")
  if damage == "receipt":
    (group / "receipt.json").unlink()
  elif damage == "rows":
    (group / "rows.jsonl").write_bytes(b"truncated")
  elif damage == "clip":
    clip = tmp_path / export_fixture[2][0]["audio_path"]
    clip.write_bytes(clip.read_bytes() + b"corrupted")
  elif damage == "archive":
    archive = export_fixture[4]
    archive.write_bytes(archive.read_bytes() + b"corrupted")
  else:
    prepared = export_fixture[3]
    prepared.write_bytes(prepared.read_bytes() + b"\n")
  output = tmp_path / "unpublished.jsonl"
  result = _run(
    export_fixture, output, "--resume", "--shard-dir", str(shards), check=False
  )
  assert result.returncode != 0 and message in result.stderr and not output.exists()


def test_equal_clip_hash_still_requires_exact_samples(tmp_path, export_fixture):
  clip = tmp_path / export_fixture[2][0]["audio_path"]
  sf.write(clip, np.zeros(320, dtype=np.int16), 8000)
  path = export_fixture[3]
  prepared = json.loads(path.read_text())
  prepared["entries"][0]["source_fingerprint"] = _sha(clip)
  path.write_text(json.dumps(prepared))
  output = tmp_path / "unpublished.jsonl"
  result = _run(export_fixture, output, check=False)
  assert result.returncode != 0 and "Recording slice differs" in result.stderr
  assert not output.exists()
