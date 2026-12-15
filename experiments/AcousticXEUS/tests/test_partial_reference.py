import json
import wave
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf
from scipy.io import wavfile

from scripts.export_wav2ipa_supervision import (
  index_source_tiers,
  match_source_phones,
  verify_clip,
)
from src.datasets.manifest import (
  ManifestRecord,
  audio_sha256,
  load_manifest,
  write_manifest,
)
from src.datasets.partial_reference import (
  SPAN_PROTOCOL,
  Interval,
  _extract,
  build_benchmark,
  known_runs,
  read_rows,
  write_rows,
)
from src.evaluation.ipa import unsupported_phones
from src.evaluation.partial_reference import MASKED_PROTOCOL, evaluate, score_masked


@pytest.mark.parametrize(
  ("phones", "expected"),
  [
    ("a?b", ["a", "b"]),
    ("a??b", ["a", "b"]),
    ("?ab?", ["ab"]),
    ("???", []),
    ("abc", ["abc"]),
  ],
)
def test_known_runs(phones, expected):
  intervals = [
    Interval(
      i, i + 1, "unknown" if phone == "?" else "known", None if phone == "?" else phone
    )
    for i, phone in enumerate(phones)
  ]
  assert ["".join(i.phone for i in run) for run in known_runs(intervals)] == expected
  timed = [
    dict(phone="x" if p == "?" else p, start_sec=i, end_sec=i + 1)
    for i, p in enumerate(phones)
  ]
  primary, alternate, diagnostics = score_masked(intervals, timed, len(phones))
  assert primary == alternate
  assert primary["match"] == sum(map(len, expected))
  assert primary["insertion"] == primary["substitution"] == primary["deletion"] == 0
  assert diagnostics["excluded_unscored_predictions"] == phones.count("?")


def test_mask_splits_alignment_and_reports_crossings():
  intervals = [
    Interval(0, 1, "known", "a"),
    Interval(1, 2, "unknown", None),
    Interval(2, 3, "known", "b"),
  ]
  primary, alternate, timing = score_masked(
    intervals,
    [
      {"phone": "b", "start_sec": 0.2, "end_sec": 0.3},
      {"phone": "a", "start_sec": 0.75, "end_sec": 1.1},
      {"phone": "b", "start_sec": 1.1, "end_sec": 1.9},
      {"phone": "a", "start_sec": 2.2, "end_sec": 2.3},
    ],
    3,
  )
  assert primary["substitution"] == 2
  assert alternate["match"] == alternate["substitution"] == alternate["insertion"] == 1
  assert timing["excluded_boundary_crossing_predictions"] == 1
  assert timing["excluded_unscored_predictions"] == 1
  # Exact boundaries are half-open. A prediction beginning at the unknown
  # interval cannot replace the absent, known reference phone to its left.
  counts, _, _ = score_masked(
    intervals,
    [
      {"phone": "a", "start_sec": 1, "end_sec": 2},
      {"phone": "b", "start_sec": 2, "end_sec": 3},
    ],
    3,
  )
  assert counts["match"] == counts["deletion"] == 1
  assert counts["insertion"] == 0
  with pytest.raises(ValueError, match="clip-relative"):
    score_masked(intervals, [{"phone": "a", "start_sec": 3, "end_sec": 4}], 3)


@pytest.fixture
def benchmark_input(tmp_path):
  rate = 8000
  samples = np.arange(8000 * 2, dtype=np.int16).reshape(-1, 2) - 6000
  path = tmp_path / "clip.wav"
  wavfile.write(path, rate, samples)
  frozen = tmp_path / "frozen.jsonl"
  record = ManifestRecord(
    "doreco:rec:speaker%3Aref", path.name, "doreco", "toy", "sp", "test", None, 1
  )
  original = ManifestRecord(
    "complete", path.name, "doreco", "other", "sp", "test", "a", 1
  )
  write_manifest([record, original], frozen)
  origin = 2
  raw_phones = [
    (0, 0.25, "a", "a"),
    (0.25, 0.5, "<unk>", "unmapped"),
    (0.5, 0.625, "<unk>", "<unk>"),
    (0.625, 0.75, "t͜s", "ts"),
    (0.75, 1, "b", "b"),
  ]
  tier, mapped, source = [], [], []
  for start, end, phone, raw in raw_phones:
    interval = {"start_seconds": start, "end_seconds": end}
    tier.append({**interval, "label": phone})
    mapped.append(
      {
        **interval,
        "label": {
          "original": phone,
          "category": "unknown" if phone == "<unk>" else "phone",
          "tokenization": {"tokens": [{"kind": "segment", "text": phone}]},
        },
      }
    )
    source.append(
      {
        "member": "toy_ph.csv",
        "row": {
          "file": "rec",
          "speaker": "speaker",
          "ref": "ref",
          "ph": raw,
          "start": str(origin + start),
          "end": str(origin + end),
        },
      }
    )
  row = {
    "schema": "wav2ipa-doreco-supervision-v1",
    "frozen_manifest_sha256": audio_sha256(frozen),
    "wav2ipa_manifest_fingerprint": "b" * 64,
    "utt_id": record.utt_id,
    "audio_sha256": audio_sha256(path),
    "recording_id": "doreco:rec",
    "source_recording_sha256": "c" * 64,
    "source_annotation_sha256": "d" * 64,
    "sample_rate": rate,
    "source_recording_frames": 10 * rate,
    "source_start_sample": origin * rate,
    "source_end_sample": (origin + 1) * rate,
    "timestamp_coordinate_system": "frozen_clip_seconds",
    "source_phone_rows": source,
    "speaker_id": "sp",
    "language": "toy",
    "supervision": {
      "example_id": record.utt_id,
      "phone_annotations": {"annotations": tier},
      "harmonized_labels": {
        "phones": mapped,
        "warnings": [{"code": "audited_transcription"}],
      },
    },
  }
  export_path = tmp_path / "supervision.jsonl"
  write_rows(export_path, [row])
  return frozen, export_path, row, samples


def test_original_tier_matches_by_speaker_ref_and_transformed_times(
  tmp_path, benchmark_input
):
  _, _, row, _ = benchmark_input
  bundle = tmp_path / "source.zip"
  originals = [item["row"] for item in row["source_phone_rows"]]
  with ZipFile(bundle, "w") as archive:
    archive.writestr(
      "toy_ph.csv",
      "file,speaker,ref,ph,start,end\n"
      + "\n".join(
        ",".join(item[key] for key in ("file", "speaker", "ref", "ph", "start", "end"))
        for item in originals
      ),
    )
  tables = index_source_tiers([bundle], {"rec"})
  raw = tables[audio_sha256(bundle), "rec"]
  meta = {"provenance": {"utterance_ref": "ref"}}
  assert (
    match_source_phones(meta, row["supervision"], raw, 2, 8000, 8000)
    == row["source_phone_rows"]
  )
  with pytest.raises(ValueError, match="expected one original ph row"):
    match_source_phones(meta, row["supervision"], raw, 1, 8000, 8000)


def test_build_benchmark_and_evaluate_both_modes(tmp_path, benchmark_input):
  frozen, exported, row, samples = benchmark_input
  original = frozen.read_bytes()
  output = tmp_path / "derived"
  report = build_benchmark(
    frozen, exported, output, expected_frozen_sha256=row["frozen_manifest_sha256"]
  )
  assert frozen.read_bytes() == original
  assert report == json.loads((output / "coverage.json").read_text())
  assert report["totals"]["known_phones"] == 3
  assert report["totals"]["retained_known_phones"] == 2
  assert report["totals"]["candidate_spans"] == 2
  assert report["totals"]["retained_spans"] == 1
  assert report["totals"]["excluded_unknown_intervals"] == 2
  assert report["totals"]["recovered_audio_sec"] == 0.375
  assert report["per_language"]["other"]["frozen_complete_references"] == 1
  assert report["totals"]["origin/original_source_tier"] == 1
  assert report["totals"]["origin/introduced_before_archived_phone_tier"] == 1
  parents = read_rows(output / "partial.jsonl")
  assert parents[row["utt_id"]]["supervision"] == row["supervision"]
  (span,) = load_manifest(output / "spans.jsonl")
  assert unsupported_phones(["t͜s"]) == ["t͜s"]
  assert span.original_phone_tokens == ["t͜s", "b"]
  assert (span.clip_start_sec, span.clip_end_sec) == (2.625, 3)
  assert span.speaker_id == "sp" and span.recording_id == row["recording_id"]
  span_audio = output / span.audio_path
  assert span.audio_sha256 == audio_sha256(span_audio)
  waveform, rate = sf.read(span_audio, dtype="float64")
  assert rate == 8000
  np.testing.assert_array_equal(waveform, samples[5000:] / 32768)
  with wave.open(str(span_audio)) as compatible:
    assert (compatible.getframerate(), compatible.getsampwidth()) == (8000, 2)
  lineage = read_rows(output / "span_lineage.jsonl")[span.utt_id]
  assert lineage["parent_audio_sha256"] == row["audio_sha256"]
  assert lineage["source_recording_sha256"] == row["source_recording_sha256"]
  predictions = tmp_path / "predictions.jsonl"
  for model in ("PhoneticXEUS", "wav2ipa", "Allosaurus"):
    write_rows(
      predictions,
      [
        {
          "utt_id": span.utt_id,
          "model": model,
          "audio_sha256": span.audio_sha256,
          "prediction_phones": ["t͜s", "b"],
        }
      ],
    )
    result = evaluate(output / "spans.jsonl", predictions, mode="spans")
    assert (
      result["metric_protocol"] == SPAN_PROTOCOL and result["micro"]["per_percent"] == 0
    )
  timed = [
    {"phone": phone, "start_sec": a, "end_sec": b}
    for phone, a, b in (
      ("a", 0, 0.25),
      ("noise", 0.25, 0.625),
      ("t͜s", 0.625, 0.75),
      ("b", 0.75, 1),
    )
  ]
  write_rows(
    predictions,
    [
      {
        "utt_id": row["utt_id"],
        "model": "wav2ipa",
        "audio_sha256": row["audio_sha256"],
        "prediction_intervals": timed,
        "timestamp_coordinate_system": "frozen_clip_seconds",
        "alignment_method": "fixture",
      }
    ],
  )
  result = evaluate(output / "partial.jsonl", predictions, mode="masked")
  assert result["metric_protocol"] == MASKED_PROTOCOL
  assert (
    result["micro"]["reference_phones"] == 3 and result["micro"]["per_percent"] == 0
  )


@pytest.mark.parametrize(
  ("mutation", "error"),
  [
    ("manifest", "Phase 1 SHA-256"),
    ("audio", "fingerprint mismatch"),
    ("timestamp", "clip-relative annotations"),
    ("id", "exactly the frozen"),
  ],
)
def test_build_rejects_mismatched_frozen_evidence(
  tmp_path, benchmark_input, mutation, error
):
  frozen, exported, row, _ = benchmark_input
  if mutation == "manifest":
    frozen.write_bytes(frozen.read_bytes() + b"\n")
  elif mutation == "audio":
    row["audio_sha256"] = "0" * 64
  elif mutation == "timestamp":
    row["source_start_sample"] += 20
    row["source_end_sample"] += 20
  else:
    row["utt_id"] = "wrong"
  write_rows(exported, [row])
  output = tmp_path / "derived"
  with pytest.raises(ValueError, match=error):
    build_benchmark(
      frozen, exported, output, expected_frozen_sha256=row["frozen_manifest_sha256"]
    )
  assert not output.exists()


def test_recording_sample_identity(tmp_path, benchmark_input):
  _, _, _, samples = benchmark_input
  recording = tmp_path / "recording.wav"
  waveform = np.concatenate([np.zeros((16000, 2), dtype=np.int16), samples])
  wavfile.write(recording, 8000, waveform)
  segment = {"start_seconds": 2, "end_seconds": 3}
  assert verify_clip(tmp_path / "clip.wav", recording, segment) == (
    8000,
    16000,
    24000,
    24000,
  )
  with pytest.raises(ValueError, match="slice differs"):
    verify_clip(
      tmp_path / "clip.wav", recording, {"start_seconds": 1, "end_seconds": 2}
    )


def test_shared_pcm16_encoding_reports_rounding(tmp_path):
  source = tmp_path / "original.wav"
  exact = tmp_path / "lossless.wav"
  shared = tmp_path / "shared.wav"
  samples = np.array([0.13, -0.31, 0.0], dtype=np.float64)
  wavfile.write(source, 22050, samples)
  assert _extract(str(source), exact, 0, 3, "lossless") == ("float64", 0.0)
  np.testing.assert_array_equal(sf.read(exact)[0], samples)
  encoding, error = _extract(str(source), shared, 0, 3, "pcm16")
  rounded, rate = sf.read(shared)
  assert encoding == "pcm16" and rate == 22050
  assert error == np.max(np.abs(rounded - samples))
  assert 0 < error <= 0.5 / 32768
