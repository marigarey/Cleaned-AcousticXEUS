"""Hypothesis-only CTC timing, target scoring and posterior diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.special import softmax, xlogy

from src.diagnostics.context_audio import RATE, Condition, Target
from src.evaluation.alignment import align_phones
from src.evaluation.ipa import phone_aware_normalize, segment_phones
from src.models.base import Transcription


@dataclass(frozen=True)
class Emission:
  token: str
  start_sec: float
  end_sec: float


def frame_centers(count: int, samples: int, spec: dict) -> np.ndarray:
  stride, field = spec["stride_samples"], spec["receptive_field_samples"]
  expected = max(0, 1 + (samples - field) // stride)
  if count != expected or spec["sampling_rate"] != RATE:
    raise ValueError(f"CTC frame count {count} disagrees with frontend ({expected})")
  return (np.arange(count, dtype=float) * stride + field / 2) / RATE


def greedy_runs(
  ids: np.ndarray,
  centers: np.ndarray,
  vocabulary: tuple[str, ...],
  blank_id: int,
  frame_stride_sec: float,
  duration: float,
) -> list[Emission]:
  """Collapse repeats before removing blank. Time runs on frontend frame cells."""
  if not 0 <= blank_id < len(vocabulary) or len(ids) != len(centers):
    raise ValueError("Invalid blank ID or CTC time grid")
  if not len(ids):
    return []
  if np.any((ids < 0) | (ids >= len(vocabulary))):
    raise ValueError("CTC argmax outside the vocabulary")
  changes = np.flatnonzero(ids[1:] != ids[:-1]) + 1
  edges = [0, *changes.tolist(), len(ids)]
  half = frame_stride_sec / 2
  return [
    Emission(
      vocabulary[ids[start]],
      max(0.0, centers[start] - half),
      min(duration, centers[end - 1] + half),
    )
    for start, end in zip(edges[:-1], edges[1:], strict=True)
    if ids[start] != blank_id
  ]


def _special(token: str) -> bool:
  return token.startswith("<") and token.endswith(">")


def render(runs: list[Emission]) -> Transcription:
  tokens = [item.token for item in runs]
  return Transcription(
    raw_phones="/".join(tokens),
    processed_ipa="".join(t for t in tokens if not _special(t)).strip(),
  )


def validate_decode(runs: list[Emission], upstream: Transcription) -> None:
  if render(runs) != upstream:
    raise RuntimeError("Timed greedy CTC disagrees with pinned upstream transcription")


def filter_emissions(
  runs: list[Emission], left: float, right: float
) -> tuple[list[Emission], list[Emission], list[Emission], list[Emission]]:
  """Full-run containment and midpoint inclusion, with explicit exclusions."""
  inside, midpoint, crossing, outside = [], [], [], []
  eps = 1e-12
  for run in runs:
    if left <= (run.start_sec + run.end_sec) / 2 < right:
      midpoint.append(run)
    if run.start_sec >= left - eps and run.end_sec <= right + eps:
      inside.append(run)
    elif run.start_sec < right - eps and run.end_sec > left + eps:
      crossing.append(run)
    else:
      outside.append(run)
  return inside, midpoint, crossing, outside


def _score(reference: tuple[str, ...], runs: list[Emission]) -> dict[str, Any]:
  text = render(runs)
  phones = segment_phones(text.processed_ipa)
  counts = {name: 0 for name in ("match", "substitution", "deletion", "insertion")}
  phone_ops = [{**counts} for _ in reference]
  reference_index = 0
  for step in align_phones(list(reference), phones):
    counts[step.operation] += 1
    if step.reference_index is not None:
      reference_index = step.reference_index + 1
      phone_ops[step.reference_index][step.operation] += 1
    else:
      # Attribute an insertion to the following reference phone, or the last
      # phone at the right edge, only for contextual stratification.
      phone_ops[min(reference_index, len(reference) - 1)][step.operation] += 1
  return {
    **counts,
    "reference_phones": len(reference),
    "raw_empty": not bool(text.raw_phones),
    "postprocessing_empty": bool(text.raw_phones) and not bool(text.processed_ipa),
    "empty": not bool(phones),
    "raw_emitted_phones": len(runs),
    "emitted_phones": len(phones),
    "raw_prediction": text.raw_phones,
    "processed_prediction": text.processed_ipa,
    "phone_operations": phone_ops,
  }


def waveform_stats(samples: np.ndarray, silence_threshold: float) -> dict:
  if not len(samples):
    return dict.fromkeys(("rms", "peak", "mean", "variance", "silence_proportion"))
  values = samples.astype(np.float64)
  return {
    "rms": float(np.sqrt(np.mean(values**2))),
    "peak": float(np.max(np.abs(values))),
    "mean": float(values.mean()),
    "variance": float(values.var()),
    "silence_proportion": float(np.mean(np.abs(values) <= silence_threshold)),
  }


def analyze_logits(
  logits: np.ndarray,
  spec: dict,
  vocabulary: tuple[str, ...],
  condition: Condition,
  target: Target,
  *,
  upstream: Transcription | None = None,
  include_emissions: bool = False,
) -> dict[str, Any]:
  if (
    logits.ndim != 2
    or logits.shape[1] != len(vocabulary)
    or not np.isfinite(logits).all()
  ):
    raise ValueError("Invalid CTC logits")
  centers = frame_centers(len(logits), len(condition.samples), spec)
  ids = np.argmax(logits, axis=1)
  blank = spec["blank_id"]
  step = spec["stride_samples"] / RATE
  width = spec["receptive_field_samples"] / RATE
  duration = len(condition.samples) / RATE
  left, right = condition.target_start_sec, condition.target_end_sec
  selected = (centers >= left) & (centers < right)
  runs = greedy_runs(ids, centers, vocabulary, blank, step, duration)
  if upstream is not None:
    validate_decode(runs, upstream)
  contained, midpoint, crossing, outside = filter_emissions(runs, left, right)
  target_only = greedy_runs(
    ids[selected], centers[selected], vocabulary, blank, step, duration
  )
  scores = {
    "target_frames": _score(target.reference, target_only),
    "full_contained": _score(target.reference, contained),
    "full_midpoint": _score(target.reference, midpoint),
  }
  full = render(runs)
  probs = softmax(logits[selected].astype(np.float64), axis=1)
  nonblank = np.arange(len(vocabulary)) != blank
  maxima = probs[:, nonblank].max(axis=1)
  frame_summary = {
    "target_frames": int(selected.sum()),
    "input_frames": len(centers),
    "fully_contained_receptive_fields": int(
      np.sum(
        (centers - width / 2 >= left - 1e-12) & (centers + width / 2 <= right + 1e-12)
      )
    ),
    "frames_per_reference_phone": float(selected.sum() / len(target.reference)),
    "mean_blank_probability": float(probs[:, blank].mean()) if len(probs) else None,
    "blank_argmax_fraction": float(np.mean(ids[selected] == blank))
    if len(probs)
    else None,
    "mean_max_nonblank_probability": float(maxima.mean()) if len(probs) else None,
    "max_nonblank_probability": float(maxima.max()) if len(probs) else None,
    "mean_frame_entropy_nats": float(-xlogy(probs, probs).sum(axis=1).mean())
    if len(probs)
    else None,
  }
  vocab_ids: dict[str, list[int]] = {}
  for index, token in enumerate(vocabulary):
    if index != blank and not _special(token):
      vocab_ids.setdefault(phone_aware_normalize(token), []).append(index)
  phones = []
  target_centers = centers[selected] - left
  for index, (phone, (a, b)) in enumerate(
    zip(target.reference, target.phone_bounds, strict=True)
  ):
    own = (target_centers >= a) & (target_centers < b)
    columns = vocab_ids.get(phone_aware_normalize(phone), [])
    support = probs[own][:, columns].sum(axis=1) if columns else np.array([])
    phones.append(
      {
        "phone": phone,
        "start_in_target_sec": a,
        "end_in_target_sec": b,
        "frames": int(own.sum()),
        "vocabulary_supported": bool(columns),
        "mean_posterior": float(support.mean()) if len(support) else None,
        "peak_posterior": float(support.max()) if len(support) else None,
        "argmax_frames": int(np.isin(ids[selected][own], columns).sum()),
      }
    )
    if index == 0 or index == len(target.reference) - 1:
      phones[-1]["position"] = "first" if index == 0 else "last"
    else:
      phones[-1]["position"] = "interior"
  result = {
    **frame_summary,
    "scores": scores,
    "reference_phone_support": phones,
    "full_raw_empty": not bool(full.raw_phones),
    "full_postprocessing_empty": bool(full.raw_phones) and not bool(full.processed_ipa),
    "full_processed_empty": not bool(full.processed_ipa),
    "full_raw_emitted_phones": len(runs),
    "full_emitted_phones": len(segment_phones(full.processed_ipa)),
    "crossing_emissions": len(crossing),
    "outside_emissions": len(outside),
  }
  if include_emissions:
    result["full_emissions"] = [asdict(emission) for emission in runs]
  return result
