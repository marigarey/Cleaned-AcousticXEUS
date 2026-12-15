"""Build known-span and masked-reference benchmarks from frozen DoReCo evidence."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from math import ceil, floor, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import soundfile as sf
from scipy.io import wavfile

from src.artifacts import atomic_write_json, atomic_write_text, sha256_json
from src.datasets.manifest import (
  ManifestRecord,
  audio_sha256,
  load_manifest,
  write_manifest,
)
from src.evaluation.ipa import phone_aware_normalize

SCHEMA = "doreco-partial-reference-v1"
SPAN_PROTOCOL = "doreco_known_span_per_v1"
TIME_EPS = 1e-8


def read_rows(path: str | Path) -> dict[str, dict[str, Any]]:
  rows = {}
  with Path(path).open(encoding="utf-8") as handle:
    for line in handle:
      if line.strip():
        row = json.loads(line)
        key = row["utt_id"]
        if not isinstance(key, str) or not key or key in rows:
          raise ValueError(f"{path}: invalid or duplicate utterance ID {key!r}")
        rows[key] = row
  return rows


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
  atomic_write_text(
    path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
  )


@dataclass(frozen=True)
class Interval:
  start_sec: float
  end_sec: float
  kind: str
  phone: str | None


def validate_intervals(intervals: list[Interval], duration: float) -> None:
  previous = 0.0
  for interval in intervals:
    if not 0 <= interval.start_sec < interval.end_sec <= duration or (
      interval.start_sec < previous - TIME_EPS
    ):
      raise ValueError("Intervals must be ordered, nonoverlapping and inside the clip")
    if interval.kind == "known":
      if (
        not interval.phone
        or any(c.isspace() for c in interval.phone)
        or (interval.phone.casefold() == "<unk>")
      ):
        raise ValueError("Known intervals must supply one explicit phone token")
    elif interval.kind not in {"unknown", "unscored"} or interval.phone is not None:
      raise ValueError("Invalid unknown or unscored interval")
    previous = interval.end_sec


def known_runs(intervals: list[Interval]) -> list[list[Interval]]:
  """Separate unknown/nonphone rows and gaps in annotation coverage."""
  runs: list[list[Interval]] = []
  run: list[Interval] = []
  for interval in intervals:
    if run and (
      interval.kind != "known" or interval.start_sec > run[-1].end_sec + TIME_EPS
    ):
      runs.append(run)
      run = []
    if interval.kind == "known":
      run.append(interval)
  if run:
    runs.append(run)
  return runs


def inspect_archived_supervision(
  record: ManifestRecord, frozen_hash: str, exported: dict[str, Any]
) -> tuple[dict[str, Any], list[Interval]]:
  if (
    exported["schema"],
    exported["frozen_manifest_sha256"],
    exported["timestamp_coordinate_system"],
  ) != ("wav2ipa-doreco-supervision-v1", frozen_hash, "frozen_clip_seconds"):
    raise ValueError("Export does not identify this frozen manifest and clip timeline")
  if (exported["speaker_id"], exported["language"]) != (
    record.speaker_id,
    record.language,
  ):
    raise ValueError("Frozen speaker or language disagrees with archived identity")
  info = sf.info(record.audio_path)
  rate = exported["sample_rate"]
  first, last = exported["source_start_sample"], exported["source_end_sample"]
  duration = info.frames / info.samplerate
  if not all(
    type(x) is int for x in (rate, first, last, exported["source_recording_frames"])
  ) or (
    rate != info.samplerate
    or last - first != info.frames
    or not 0 <= first < last <= exported["source_recording_frames"]
    or record.duration_sec is None
    or not abs(record.duration_sec - duration) <= 1 / rate + TIME_EPS
  ):
    raise ValueError("Export duration or sample coordinates disagree with frozen audio")
  clip_hash = audio_sha256(record.audio_path)
  if exported["audio_sha256"] != clip_hash or record.audio_sha256 not in {
    None,
    clip_hash,
  }:
    raise ValueError("Frozen audio fingerprint mismatch")
  if record.clip_start_sec is not None and (
    abs(record.clip_start_sec - first / rate) > TIME_EPS
    or abs(record.clip_end_sec - last / rate) > TIME_EPS
  ):
    raise ValueError("Frozen manifest and source clip boundaries disagree")
  supervision = exported["supervision"]
  if supervision["example_id"] != record.utt_id:
    raise ValueError("Wrong archived supervision example")
  source_rows = exported["source_phone_rows"]
  annotations = supervision["phone_annotations"]["annotations"]
  mapped = supervision["harmonized_labels"]["phones"]
  phones = []
  intervals = []
  for archive, harmonized, source in zip(annotations, mapped, source_rows, strict=True):
    start, end = archive["start_seconds"], archive["end_seconds"]
    if (start, end, archive["label"]) != (
      harmonized["start_seconds"],
      harmonized["end_seconds"],
      harmonized["label"]["original"],
    ):
      raise ValueError("Archived annotations and harmonized phone intervals disagree")
    left = float(source["row"]["start"]) - first / rate
    right = float(source["row"]["end"]) - first / rate
    if not (
      -(1 / rate + TIME_EPS) <= left < right <= duration + 1 / rate + TIME_EPS
      and abs(start - max(0, left)) <= TIME_EPS
      and abs(end - min(duration, right)) <= TIME_EPS
    ):
      raise ValueError("Source tier times disagree with the clip-relative annotations")
    label = harmonized["label"]
    token = None
    match label["category"]:
      case "phone":
        tokens = [
          t["text"] for t in label["tokenization"]["tokens"] if t["kind"] == "segment"
        ]
        if len(tokens) != 1:
          raise ValueError("A harmonized known interval must contain one phone")
        token = phone_aware_normalize(tokens[0])
        kind = "known"
      case "unknown":
        kind = "unknown"
      case "silence" | "noise" | "artifact":
        kind = "unscored"
      case _:
        raise ValueError("Unrecognized archived annotation category")
    origin = None
    if kind == "unknown" and archive["label"].strip().casefold() == "<unk>":
      origin = (
        "original_source_tier"
        if source["row"]["ph"].strip().casefold() == "<unk>"
        else "introduced_before_archived_phone_tier"
      )
    interval = Interval(start, min(end, duration), kind, token)
    intervals.append(interval)
    phones.append({**asdict(interval), "unknown_marker_origin": origin})
  if not phones:
    raise ValueError("Missing archived phone intervals")
  validate_intervals(intervals, duration)
  return {
    **exported,
    "schema": SCHEMA,
    "audio_path": record.audio_path,
    "dataset": record.dataset,
    "split": record.split,
    "duration_sec": duration,
    "frozen_recording_id": record.recording_id,
    "reference_ipa": record.reference_ipa,
    "frozen_annotation_provenance": record.annotation_provenance,
    "source_revision": record.source_revision,
    "intervals": phones,
  }, intervals


def _extract(
  path: str, destination: Path, first: int, last: int, encoding: str
) -> tuple[str, float]:
  with sf.SoundFile(path) as source:
    source.seek(first)
    samples = source.read(last - first, always_2d=True, dtype="float64")
    if len(samples) != last - first:
      raise ValueError("Frozen audio ended before the requested span boundary")
    if not np.isfinite(samples).all():
      raise ValueError("Frozen audio contains nonfinite samples")
    pcm = np.rint(samples * 32768)
    representable = np.all((pcm >= -32768) & (pcm <= 32767))
    if encoding == "pcm16" and (not representable or source.channels > 2):
      raise ValueError("PCM16 benchmark requires unclipped mono or stereo samples")
    if encoding == "pcm16" or (representable and np.array_equal(pcm / 32768, samples)):
      maximum_error = float(np.max(np.abs(pcm / 32768 - samples)))
      wavfile.write(destination, source.samplerate, pcm.astype(np.int16))
      return "pcm16", maximum_error
    # Retain exact decoded samples when PCM16 would reduce precision.
    wavfile.write(destination, source.samplerate, samples)
    return "float64", 0.0


def build_benchmark(
  frozen_manifest: str | Path,
  supervision_export: str | Path,
  output: str | Path,
  *,
  expected_frozen_sha256: str,
  min_duration: float = 0.2,
  min_phones: int = 2,
  audio_encoding: str = "lossless",
) -> dict[str, Any]:
  if not isfinite(min_duration) or min_duration < 0 or min_phones < 1:
    raise ValueError("Minimum duration must be nonnegative and phone count positive")
  if audio_encoding not in {"lossless", "pcm16"}:
    raise ValueError("Audio encoding must be lossless or pcm16")
  frozen_path = Path(frozen_manifest).resolve()
  frozen_hash = audio_sha256(frozen_path)
  if frozen_hash != expected_frozen_sha256:
    raise ValueError("Frozen manifest differs from the supplied Phase 1 SHA-256")
  frozen = load_manifest(frozen_path, validate_paths=False)
  if any(r.dataset != "doreco" or r.split != "test" for r in frozen):
    raise ValueError("Expected the internal frozen DoReCo test manifest")
  selected = [r for r in frozen if r.reference_ipa is None]
  exported = read_rows(supervision_export)
  if not selected or {r.utt_id for r in selected} != exported.keys():
    raise ValueError("Export must cover exactly the frozen null-reference membership")
  if len({row["wav2ipa_manifest_fingerprint"] for row in exported.values()}) != 1:
    raise ValueError("Export contains mixed wav2ipa manifest fingerprints")
  root = Path(output).resolve()
  if root.exists():
    raise FileExistsError(f"Use a fresh output directory: {root}")
  root.parent.mkdir(parents=True, exist_ok=True)
  partial, spans, lineage = [], [], []
  coverage: dict[str, Counter] = defaultdict(Counter)
  for record in frozen:
    counts = coverage[record.language]
    counts["frozen_utterances"] += 1
    counts["frozen_complete_references"] += int(record.reference_ipa is not None)
    counts["frozen_null_references"] += int(record.reference_ipa is None)
  with TemporaryDirectory(dir=root.parent) as temp:
    stage = Path(temp) / "benchmark"
    (stage / "audio").mkdir(parents=True)
    for record in selected:
      path = (frozen_path.parent / Path(record.audio_path).expanduser()).resolve()
      record = replace(record, audio_path=str(path))
      try:
        row, intervals = inspect_archived_supervision(
          record, frozen_hash, exported[record.utt_id]
        )
        partial.append(row)
        counts = coverage[record.language]
        counts["audited_utterances"] += 1
        counts["audited_audio_sec"] += row["duration_sec"]
        counts["known_phones"] += sum(i.kind == "known" for i in intervals)
        counts["excluded_unknown_intervals"] += sum(
          i.kind == "unknown" for i in intervals
        )
        counts["excluded_unknown_sec"] += sum(
          i.end_sec - i.start_sec for i in intervals if i.kind == "unknown"
        )
        labels = row["supervision"]["harmonized_labels"]
        for warning in labels.get("warnings", []):
          counts[f"warning/{warning['code']}"] += 1
        for mapped in labels["phones"]:
          for warning in mapped["label"].get("warnings", []):
            counts[f"warning/{warning['code']}"] += 1
        for item in row["intervals"]:
          if item["kind"] == "unknown":
            origin = item["unknown_marker_origin"] or "no_archived_unk_marker"
            counts[f"origin/{origin}"] += 1
        rate = row["sample_rate"]
        for run in known_runs(intervals):
          counts["candidate_spans"] += 1
          counts["candidate_known_phones"] += len(run)
          counts["candidate_annotation_sec"] += run[-1].end_sec - run[0].start_sec
          first = ceil((run[0].start_sec - 1e-12) * rate)
          last = floor((run[-1].end_sec + 1e-12) * rate)
          duration = max(0, last - first) / rate
          counts["candidate_audio_sec"] += duration
          if not duration or duration < min_duration or len(run) < min_phones:
            counts["filtered_spans"] += 1
            continue
          counts["retained_spans"] += 1
          counts["retained_known_phones"] += len(run)
          counts["recovered_audio_sec"] += duration
          span_id = "doreco-span-" + sha256_json(
            [record.utt_id, row["audio_sha256"], first, last]
          )
          filename = Path("audio") / f"{span_id}.wav"
          encoding, max_error = _extract(
            record.audio_path, stage / filename, first, last, audio_encoding
          )
          token_list = [i.phone for i in run]
          source_offset = row["source_start_sample"]
          span_start, span_end = source_offset + first, source_offset + last
          spans.append(
            replace(
              record,
              utt_id=span_id,
              audio_path=str(filename),
              duration_sec=duration,
              reference_ipa=" ".join(token_list),
              original_phone_tokens=token_list,
              reference_type=SPAN_PROTOCOL,
              annotation_provenance=f"{SCHEMA}:{record.utt_id}:{row['source_annotation_sha256']}",
              recording_id=row["recording_id"],
              clip_start_sec=span_start / rate,
              clip_end_sec=span_end / rate,
              audio_sha256=audio_sha256(stage / filename),
            )
          )
          lineage.append(
            {
              "utt_id": span_id,
              "parent_utt_id": record.utt_id,
              "audio_sha256": spans[-1].audio_sha256,
              "parent_audio_sha256": row["audio_sha256"],
              "source_recording_sha256": row["source_recording_sha256"],
              "source_annotation_sha256": row["source_annotation_sha256"],
              "parent_start_sample": first,
              "parent_end_sample": last,
              "source_start_sample": span_start,
              "source_end_sample": span_end,
              "sample_rate": rate,
              "audio_encoding": encoding,
              "max_abs_sample_quantization_error": max_error,
              "reference_phones": token_list,
              "phone_intervals_in_parent_sec": [asdict(i) for i in run],
            }
          )
      except (KeyError, ValueError, OSError) as exc:
        raise ValueError(f"{record.utt_id}: {exc}") from exc
    totals = sum(coverage.values(), Counter())
    zero_fields = dict.fromkeys(
      (
        "audited_utterances",
        "audited_audio_sec",
        "known_phones",
        "excluded_unknown_intervals",
        "excluded_unknown_sec",
        "candidate_spans",
        "candidate_known_phones",
        "candidate_annotation_sec",
        "candidate_audio_sec",
        "filtered_spans",
        "retained_spans",
        "retained_known_phones",
        "recovered_audio_sec",
      ),
      0,
    )

    def summary(counts):
      known = counts["known_phones"]
      duration = counts["audited_audio_sec"]
      return {
        **zero_fields,
        **counts,
        "known_phone_retention": counts["retained_known_phones"] / known
        if known
        else None,
        "recovered_audio_fraction": counts["recovered_audio_sec"] / duration
        if duration
        else None,
      }

    write_rows(stage / "partial.jsonl", partial)
    write_manifest(spans, stage / "spans.jsonl")
    write_rows(stage / "span_lineage.jsonl", lineage)
    report = {
      "schema": SCHEMA,
      "span_protocol": SPAN_PROTOCOL,
      "frozen_manifest_sha256": frozen_hash,
      "wav2ipa_manifest_fingerprint": partial[0]["wav2ipa_manifest_fingerprint"],
      "supervision_export_sha256": audio_sha256(supervision_export),
      "partial_manifest_sha256": audio_sha256(stage / "partial.jsonl"),
      "span_manifest_sha256": audio_sha256(stage / "spans.jsonl"),
      "audio_encoding": audio_encoding,
      "quantized_spans": sum(
        r["max_abs_sample_quantization_error"] > 0 for r in lineage
      ),
      "thresholds": {"min_duration_sec": min_duration, "min_phones": min_phones},
      "totals": summary(totals),
      "per_language": {
        language: summary(counts) for language, counts in coverage.items()
      },
    }
    atomic_write_json(stage / "coverage.json", report)
    stage.rename(root)
  return report


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--frozen-manifest", required=True)
  parser.add_argument("--frozen-sha256", required=True)
  parser.add_argument("--supervision-export", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--min-duration", type=float, default=0.2)
  parser.add_argument("--min-phones", type=int, default=2)
  parser.add_argument(
    "--audio-encoding", choices=("lossless", "pcm16"), default="lossless"
  )
  args = parser.parse_args()
  build_benchmark(
    args.frozen_manifest,
    args.supervision_export,
    args.output,
    expected_frozen_sha256=args.frozen_sha256,
    min_duration=args.min_duration,
    min_phones=args.min_phones,
    audio_encoding=args.audio_encoding,
  )


if __name__ == "__main__":
  main()
