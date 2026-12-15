"""Verify recovered DoReCo lineage and construct paired acoustic conditions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import ceil, floor, gcd
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from src.artifacts import sha256_json
from src.datasets.manifest import ManifestRecord, audio_sha256
from src.datasets.partial_reference import SCHEMA, SPAN_PROTOCOL

RATE = 16_000


@dataclass(frozen=True)
class Target:
  span: np.ndarray
  parent: np.ndarray
  native_rate: int
  start: int
  stop: int
  source_start: int
  reference: tuple[str, ...]
  phone_bounds: tuple[tuple[float, float], ...]
  quantization_error: float


@dataclass(frozen=True)
class Condition:
  name: str
  samples: np.ndarray
  target_start_sec: float
  target_end_sec: float
  requested_ms: int | None = None
  left_native_samples: int | None = None
  right_native_samples: int | None = None
  parent_start_sample: int | None = None


@lru_cache(maxsize=8)
def _read_snapshot(
  path: Path, expected_hash: str, _stat_identity: tuple[int, int, int, int]
) -> tuple[np.ndarray, int, str]:
  if audio_sha256(path) != expected_hash:
    raise ValueError(f"Audio fingerprint mismatch: {path}")
  with sf.SoundFile(path) as audio:
    samples = audio.read(dtype="float64", always_2d=True)
    if not samples.size or not np.isfinite(samples).all():
      raise ValueError(f"Invalid decoded audio: {path}")
    return samples, audio.samplerate, audio.subtype


def _read_verified(path: Path, expected_hash: str) -> tuple[np.ndarray, int, str]:
  info = path.stat()
  return _read_snapshot(
    path, expected_hash, (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
  )


def verified_target(
  span: ManifestRecord,
  span_path: Path,
  lineage: dict[str, Any],
  parent: ManifestRecord,
  parent_path: Path,
  partial: dict[str, Any],
  frozen_sha256: str,
) -> Target:
  if span.reference_type != SPAN_PROTOCOL or (
    partial["schema"],
    partial["timestamp_coordinate_system"],
  ) != (SCHEMA, "frozen_clip_seconds"):
    raise ValueError("Unexpected span or partial-parent schema")
  if not (
    span.utt_id == lineage["utt_id"]
    and parent.utt_id == lineage["parent_utt_id"] == partial["utt_id"]
    and span.audio_sha256 == lineage["audio_sha256"]
    and partial["audio_sha256"] == lineage["parent_audio_sha256"]
    and partial["frozen_manifest_sha256"] == frozen_sha256
    and parent.audio_sha256 in {None, partial["audio_sha256"]}
    and span.recording_id == partial["recording_id"]
    and parent.recording_id == partial["frozen_recording_id"]
    and parent.reference_ipa == partial["reference_ipa"]
    and lineage["source_recording_sha256"] == partial["source_recording_sha256"]
    and lineage["source_annotation_sha256"] == partial["source_annotation_sha256"]
  ):
    raise ValueError("Span, lineage, and frozen parent identities disagree")
  for field in ("dataset", "split", "language", "speaker_id"):
    if not getattr(parent, field) == getattr(span, field) == partial[field]:
      raise ValueError(f"Frozen and derived {field} disagree")
  source, rate, _ = _read_verified(parent_path, partial["audio_sha256"])
  observed, clip_rate, subtype = _read_verified(span_path, span.audio_sha256)
  first, last = lineage["parent_start_sample"], lineage["parent_end_sample"]
  source_first = partial["source_start_sample"]
  source_last = partial["source_end_sample"]
  if not (
    all(type(n) is int for n in (first, last, source_first, source_last))
    and rate == clip_rate == lineage["sample_rate"] == partial["sample_rate"]
    and 0 <= first < last <= len(source)
    and 0 <= source_first < source_last <= partial["source_recording_frames"]
    and (source_last - source_first) == len(source)
    and observed.shape == (last - first, source.shape[1])
    and source_first + first == lineage["source_start_sample"]
    and source_first + last == lineage["source_end_sample"]
    and span.utt_id
    == "doreco-span-"
    + sha256_json([parent.utt_id, partial["audio_sha256"], first, last])
    and span.clip_start_sec is not None
    and span.clip_end_sec is not None
    and abs(span.clip_start_sec - (source_first + first) / rate) <= 1e-8
    and abs(span.clip_end_sec - (source_first + last) / rate) <= 1e-8
    and span.duration_sec is not None
    and abs(span.duration_sec - len(observed) / rate) <= 1e-8
    and abs(partial["duration_sec"] - len(source) / rate) <= 1e-8
    and parent.duration_sec is not None
    and abs(parent.duration_sec - len(source) / rate) <= 1 / rate + 1e-8
  ):
    raise ValueError("Span or parent sample coordinates disagree")
  if parent.clip_start_sec is not None and (
    abs(parent.clip_start_sec - source_first / rate) > 1e-8
    or abs(parent.clip_end_sec - source_last / rate) > 1e-8
  ):
    raise ValueError("Frozen parent recording coordinates disagree")
  original = source[first:last]
  expected = original
  if lineage["audio_encoding"] == "pcm16" and subtype == "PCM_16":
    expected = np.rint(original * 32768) / 32768
  elif (lineage["audio_encoding"], subtype) != ("float64", "DOUBLE"):
    raise ValueError("Span encoding and lineage disagree")
  error = float(np.max(np.abs(original - observed)))
  if (
    not np.array_equal(observed, expected)
    or abs(error - lineage["max_abs_sample_quantization_error"]) > 1e-12
  ):
    raise ValueError("Recovered waveform does not reproduce recorded PCM quantization")
  phones = lineage["phone_intervals_in_parent_sec"]
  ref = tuple(lineage["reference_phones"])
  if not phones or not (
    ref == tuple(span.original_phone_tokens or []) == tuple(p["phone"] for p in phones)
    and span.reference_ipa == " ".join(ref)
    and first == ceil((phones[0]["start_sec"] - 1e-12) * rate)
    and last == floor((phones[-1]["end_sec"] + 1e-12) * rate)
  ):
    raise ValueError("Reference phones and sample-rounded target bounds disagree")
  known = {
    (p["start_sec"], p["end_sec"], p["phone"])
    for p in partial["intervals"]
    if p["kind"] == "known"
  }
  bounds = []
  previous = phones[0]["start_sec"]
  for p in phones:
    a, b = p["start_sec"], p["end_sec"]
    if not (
      p["kind"] == "known"
      and (a, b, p["phone"]) in known
      and abs(a - previous) <= 1e-8
      and 0 <= a < b <= len(source) / rate
    ):
      raise ValueError("Span phone timestamps disagree with the verified parent tier")
    bounds.append(
      (max(0.0, a - first / rate), min((last - first) / rate, b - first / rate))
    )
    previous = b
  return Target(
    observed, source, rate, first, last, source_first, ref, tuple(bounds), error
  )


def to_model_audio(samples: np.ndarray, rate: int) -> np.ndarray:
  """Match AcousticXEUS batch input conversion without writing a new WAV."""
  mono = samples.astype(np.float32).mean(axis=1, dtype=np.float32)
  if len(mono) and rate != RATE:
    factor = gcd(rate, RATE)
    mono = resample_poly(mono, RATE // factor, rate // factor)
  return np.ascontiguousarray(mono, dtype=np.float32)


def build_conditions(
  target: Target, extensions_ms: list[int], *, fixed_silence_sec: float = 0.0
) -> tuple[np.ndarray, list[Condition]]:
  rate, first, last = target.native_rate, target.start, target.stop
  base = to_model_audio(target.span, rate)
  seconds = (last - first) / rate
  conditions = [Condition("original", base, 0, seconds, parent_start_sample=first)]
  for ms in extensions_ms:
    wanted = round(ms * rate / 1000)
    left = min(wanted, first)
    right = min(wanted, len(target.parent) - last)
    context_left = to_model_audio(target.parent[first - left : first], rate)
    context_right = to_model_audio(target.parent[last : last + right], rate)
    offset = len(context_left) / RATE
    for name, lpart, rpart in (
      ("real", context_left, context_right),
      ("silence", np.zeros_like(context_left), np.zeros_like(context_right)),
    ):
      conditions.append(
        Condition(
          f"{name}_{ms}ms",
          np.concatenate((lpart, base, rpart)),
          offset,
          offset + seconds,
          ms,
          left,
          right,
          first - left if name == "real" else None,
        )
      )
  if fixed_silence_sec and (extra := round(fixed_silence_sec * RATE) - len(base)) > 0:
    left_pad = extra // 2
    offset = left_pad / RATE
    conditions.append(
      Condition(
        "fixed_silence",
        np.pad(base, (left_pad, extra - left_pad)),
        offset,
        offset + seconds,
      )
    )
  full = to_model_audio(target.parent, rate)
  conditions.append(
    Condition(
      "full_parent",
      full,
      first / rate,
      last / rate,
      left_native_samples=first,
      right_native_samples=len(target.parent) - last,
      parent_start_sample=0,
    )
  )
  return base, conditions


def target_waveform_difference(condition: Condition, reference: np.ndarray) -> dict:
  """Compare at the target's physical sample phase, interpolating only for audit."""
  coordinates = condition.target_start_sec * RATE + np.arange(len(reference))
  if condition.name == "full_parent":
    observed = np.interp(
      coordinates, np.arange(len(condition.samples)), condition.samples
    )
  else:
    start = round(condition.target_start_sec * RATE)
    observed = condition.samples[start : start + len(reference)]
    if not np.array_equal(observed, reference):
      raise ValueError("Controlled condition altered the original 16 kHz target")
  delta = observed - reference
  return {
    "max_abs": float(np.max(np.abs(delta))),
    "rms": float(np.sqrt(np.mean(delta**2))),
    "target_start_phase_samples": float(coordinates[0] - round(coordinates[0])),
  }


def continuous_context_difference(
  condition: Condition, target: Target, base: np.ndarray
) -> dict:
  """Audit the target change a joint native-rate resample would have introduced."""
  assert (
    condition.parent_start_sample is not None
    and condition.right_native_samples is not None
  )
  native_first = condition.parent_start_sample
  native_end = target.stop + condition.right_native_samples
  native = np.concatenate(
    (
      target.parent[native_first : target.start],
      target.span,
      target.parent[target.stop : native_end],
    )
  )
  joint = to_model_audio(native, target.native_rate)
  left = (target.start - native_first) / target.native_rate
  virtual = Condition(
    "full_parent", joint, left, left + len(target.span) / target.native_rate
  )
  return target_waveform_difference(virtual, base)
