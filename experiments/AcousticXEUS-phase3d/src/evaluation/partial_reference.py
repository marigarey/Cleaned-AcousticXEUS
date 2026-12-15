"""Score DoReCo known spans or mask a full utterance using timed hypotheses."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from typing import Any

from src.artifacts import atomic_write_json
from src.datasets.manifest import audio_sha256, load_manifest
from src.datasets.partial_reference import (
  SCHEMA,
  SPAN_PROTOCOL,
  TIME_EPS,
  Interval,
  known_runs,
  read_rows,
  validate_intervals,
)
from src.evaluation.alignment import align_phones
from src.evaluation.ipa import phone_aware_normalize, segment_phones

MASKED_PROTOCOL = "doreco_masked_full_utterance_per_v1"


def _edits(reference: list[str], hypothesis: list[str]) -> Counter:
  counts = Counter(step.operation for step in align_phones(reference, hypothesis))
  counts["reference_phones"] = len(reference)
  return counts


def _rates(counts: Counter) -> dict[str, Any]:
  errors = sum(counts[name] for name in ("substitution", "insertion", "deletion"))
  denominator = counts["reference_phones"]
  return {
    "reference_phones": denominator,
    "matches": counts["match"],
    "substitutions": counts["substitution"],
    "insertions": counts["insertion"],
    "deletions": counts["deletion"],
    "errors": errors,
    "per_percent": 100 * errors / denominator if denominator else None,
  }


def _token(value: Any) -> str:
  if not isinstance(value, str) or not value or any(c.isspace() for c in value):
    raise ValueError("Expected an explicit nonempty hypothesis phone")
  return phone_aware_normalize(value)


def score_masked(
  intervals: list[Interval],
  predictions: list[dict[str, Any]],
  duration: float,
  *,
  boundary_tolerance: float = 0.02,
) -> tuple[Counter, Counter, Counter]:
  """Align independently in each known run; report midpoint sensitivity."""
  if (
    not isfinite(duration)
    or duration <= 0
    or not (isfinite(boundary_tolerance) and boundary_tolerance >= 0)
  ):
    raise ValueError("Invalid utterance duration or boundary tolerance")
  validate_intervals(intervals, duration)
  runs = known_runs(intervals)
  strict: list[list[str]] = [[] for _ in runs]
  midpoint: list[list[str]] = [[] for _ in runs]
  diagnostics: Counter = Counter()
  bounds = [(run[0].start_sec, run[-1].end_sec) for run in runs]
  boundaries = [t for pair in bounds for t in pair if 0 < t < duration]
  previous = 0.0
  index = 0
  for item in predictions:
    phone = _token(item["phone"])
    start, end = item["start_sec"], item["end_sec"]
    if not 0 <= start < end <= duration or start < previous - TIME_EPS:
      raise ValueError("Timed predictions must be ordered, disjoint and clip-relative")
    previous = end
    center = start + (end - start) / 2
    diagnostics["timed_predictions"] += 1
    if any(
      start - boundary_tolerance <= b <= end + boundary_tolerance for b in boundaries
    ):
      diagnostics["predictions_near_mask_boundary"] += 1
    while index < len(bounds) and center >= bounds[index][1]:
      index += 1
    if index < len(bounds) and bounds[index][0] <= center:
      left, right = bounds[index]
      midpoint[index].append(phone)
      if left <= start and end <= right:
        strict[index].append(phone)
        continue
    if any(start < right and left < end for left, right in bounds):
      diagnostics["excluded_boundary_crossing_predictions"] += 1
    else:
      diagnostics["excluded_unscored_predictions"] += 1
  primary, sensitivity = Counter(), Counter()
  for run, phones, alternative in zip(runs, strict, midpoint, strict=True):
    reference = [item.phone for item in run]
    primary.update(_edits(reference, phones))
    sensitivity.update(_edits(reference, alternative))
  return primary, sensitivity, diagnostics


def evaluate(
  manifest: str | Path,
  predictions: str | Path,
  *,
  mode: str,
  boundary_tolerance: float = 0.02,
) -> dict[str, Any]:
  if mode == "spans":
    examples = {r.utt_id: r.to_dict() for r in load_manifest(manifest)}
    if any(r["reference_type"] != SPAN_PROTOCOL for r in examples.values()):
      raise ValueError("Expected generated DoReCo known spans")
    protocol = SPAN_PROTOCOL
  elif mode == "masked":
    examples = read_rows(manifest)
    if not examples or any(r["schema"] != SCHEMA for r in examples.values()):
      raise ValueError("Expected a nonempty DoReCo partial-reference manifest")
    protocol = MASKED_PROTOCOL
  else:
    raise ValueError(f"Unknown partial-reference mode {mode!r}")
  hypotheses = read_rows(predictions)
  if examples.keys() != hypotheses.keys():
    missing = sorted(examples.keys() - hypotheses.keys())
    extra = sorted(hypotheses.keys() - examples.keys())
    raise ValueError(
      f"Prediction membership mismatch: missing={missing[:5]}, extra={extra[:5]}"
    )
  models = {r.get("model") or r.get("model_id") for r in hypotheses.values()}
  if len(models) != 1 or None in models:
    raise ValueError("Each prediction file must identify exactly one model")
  metrics: dict[str, Counter] = defaultdict(Counter)
  timings: dict[str, Counter] = defaultdict(Counter)
  alternatives: dict[str, Counter] = defaultdict(Counter)
  timing_methods: Counter = Counter()
  details = []
  for key, example in examples.items():
    hypothesis = hypotheses[key]
    if not example["audio_sha256"] or example["audio_sha256"] != hypothesis.get(
      "audio_sha256"
    ):
      raise ValueError(f"{key}: prediction audio fingerprint mismatch")
    if (
      hypothesis.get("error") is not None
      or hypothesis.get("inference_error") is not None
    ):
      raise ValueError(
        f"{key}: resolve inference failures before scoring complete membership"
      )
    if (
      "reference_ipa" in hypothesis
      and hypothesis["reference_ipa"] != example["reference_ipa"]
    ):
      raise ValueError(f"{key}: prediction reference differs from the benchmark")
    language = example["language"]
    if mode == "masked":
      if hypothesis.get("timestamp_coordinate_system") != "frozen_clip_seconds":
        raise ValueError(f"{key}: timestamps must use frozen clip seconds")
      method = hypothesis.get("alignment_method")
      if not isinstance(method, str) or not method.strip():
        raise ValueError(f"{key}: supply alignment_method for the timed hypothesis")
      timing_methods[method] += 1
      timed_phones = hypothesis["prediction_intervals"]
      if not isinstance(timed_phones, list):
        raise ValueError(f"{key}: prediction_intervals must be a list")
      intervals = [
        Interval(**{k: v for k, v in item.items() if k != "unknown_marker_origin"})
        for item in example["intervals"]
      ]
      counts, alternate, timing = score_masked(
        intervals,
        timed_phones,
        example["duration_sec"],
        boundary_tolerance=boundary_tolerance,
      )
      timings[language].update(timing)
      alternatives[language].update(alternate)
    else:
      reference = example["original_phone_tokens"]
      if not reference or " ".join(reference) != example["reference_ipa"]:
        raise ValueError(f"{key}: missing authoritative span reference tokens")
      if isinstance(hypothesis.get("prediction_phones"), list):
        phones = [_token(phone) for phone in hypothesis["prediction_phones"]]
      else:
        ipa = hypothesis.get("processed_ipa", hypothesis.get("prediction_ipa"))
        if not isinstance(ipa, str):
          raise ValueError(f"{key}: missing predicted phones or IPA transcription")
        phones = segment_phones(ipa)
      counts = _edits(reference, phones)
    metrics[language].update(counts)
    details.append({"utt_id": key, "language": language, **_rates(counts)})
  report = {
    "metric_protocol": protocol,
    "model": next(iter(models)),
    "manifest_sha256": audio_sha256(manifest),
    "predictions_sha256": audio_sha256(predictions),
    "utterances": len(examples),
    "utterances_with_scored_reference": sum(
      row["reference_phones"] > 0 for row in details
    ),
    "micro": _rates(sum(metrics.values(), Counter())),
    "per_language": {lang: _rates(counts) for lang, counts in metrics.items()},
    "per_utterance": details,
    "comparison_scope": (
      "Compare models within this protocol on identical manifest membership."
    ),
  }
  if mode == "masked":
    report["alignment_uncertainty"] = {
      "alignment_methods": dict(timing_methods),
      "boundary_tolerance_sec": boundary_tolerance,
      "counts": dict(sum(timings.values(), Counter())),
      "per_language": {lang: dict(counts) for lang, counts in timings.items()},
      "midpoint_assignment_sensitivity": _rates(sum(alternatives.values(), Counter())),
      "interpretation": (
        "Sensitivity to boundary assignment only. Absolute timing error is unmeasured."
      ),
    }
  return report


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--mode", choices=("spans", "masked"), required=True)
  parser.add_argument("--manifest", required=True)
  parser.add_argument("--predictions", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--boundary-tolerance", type=float, default=0.02)
  args = parser.parse_args()
  output = Path(args.output)
  if output.exists():
    raise FileExistsError(f"Use a new evaluation output file: {output}")
  atomic_write_json(
    output,
    evaluate(
      args.manifest,
      args.predictions,
      mode=args.mode,
      boundary_tolerance=args.boundary_tolerance,
    ),
  )


if __name__ == "__main__":
  main()
