"""Consistent feature scoring and recording-cluster matched comparisons."""

import unicodedata
from collections import Counter, defaultdict

from src.evaluation.alignment import align_phones
from src.evaluation.ipa import phone_aware_normalize
from src.evaluation.metrics import aggregate, token_metrics
from src.evaluation.statistical_tests import paired_bootstrap_difference


def score_tokens(reference, hypothesis):
  return token_metrics(
    [phone_aware_normalize(phone) for phone in reference],
    [phone_aware_normalize(phone) for phone in hypothesis],
  )


def summarize(rows):
  report = aggregate(rows)
  supported = [row for row in rows if row["fed"] is not None]
  report["feature_coverage"] = {
    "examples_scored": len(supported),
    "examples_total": len(rows),
    "reference_phones_scored": sum(row["reference_phone_count"] for row in supported),
    "reference_phones_total": report["reference_phones"],
    "unsupported_phones": dict(
      Counter(phone for row in rows for phone in row["unsupported_ipa"])
    ),
  }
  return report


def _marks(phone):
  return tuple(
    ch for ch in phone if unicodedata.category(ch) in {"Mn", "Mc", "Lm", "Sk"}
  )


def phone_analysis(rows, records):
  records = {row["utt_id"]: row for row in records}
  durations = defaultdict(Counter)
  diacritics = Counter()
  for row in rows:
    intervals = [
      item
      for item in records[row["utt_id"]].get("intervals", [])
      if item["kind"] == "known"
    ]
    verified = [phone_aware_normalize(item["phone"]) for item in intervals] == row[
      "reference_tokens"
    ]
    for step in align_phones(row["reference_tokens"], row["hypothesis_tokens"]):
      if step.operation == "substitution" and _marks(step.reference_phone) != _marks(
        step.predicted_phone
      ):
        diacritics[(step.reference_phone, step.predicted_phone)] += 1
      if verified and step.reference_index is not None:
        interval = intervals[step.reference_index]
        duration = interval["end_sec"] - interval["start_sec"]
        bucket = (
          "<40ms" if duration < 0.04 else "40–80ms" if duration < 0.08 else ">=80ms"
        )
        durations[bucket][step.operation] += 1
  return {
    "phone_duration_strata": {
      label: {
        "operations": dict(counts),
        "reference_phones": sum(counts.values()),
        "reference_error_rate": 100
        * (counts["substitution"] + counts["deletion"])
        / sum(counts.values()),
      }
      for label, counts in durations.items()
    },
    "diacritic_substitutions": [
      {"reference": ref, "hypothesis": hyp, "count": count}
      for (ref, hyp), count in sorted(diacritics.items())
    ],
  }


def paired(left, right, *, repetitions, seed):
  reference = {row["utt_id"]: row for row in right}
  if (
    len(reference) != len(right) or {row["utt_id"] for row in left} != reference.keys()
  ):
    raise ValueError("Matched Phase 3C comparisons require identical example coverage")
  if any(
    (row["reference_tokens"], row["recording_cluster"])
    != (
      reference[row["utt_id"]]["reference_tokens"],
      reference[row["utt_id"]]["recording_cluster"],
    )
    for row in left
  ):
    raise ValueError("Matched comparisons disagree on references or recording clusters")
  result = {}
  specs = {"per": "errors", "deletion_rate": "deletions", "pfer": "fed", "fed": "fed"}
  for name, key in specs.items():
    subset = [
      row
      for row in left
      if row[key] is not None
      and reference[row["utt_id"]][key] is not None
      and row["reference_phone_count"] > 0
    ]
    if not subset:
      result[name] = {
        "matched_examples": 0,
        "matched_reference_phones": 0,
        "difference": None,
      }
      continue
    controls = [reference[row["utt_id"]] for row in subset]

    def metric(sample, key=key, name=name):
      total = sum(row[key] for row in sample)
      return (
        total
        if name == "fed"
        else 100 * total / sum(row["reference_phone_count"] for row in sample)
      )

    comparison = paired_bootstrap_difference(
      subset,
      controls,
      metric,
      cluster_field="recording_cluster",
      repetitions=repetitions,
      seed=seed,
    )
    baseline = metric(controls)
    comparison.update(
      matched_examples=len(subset),
      total_examples=len(left),
      matched_reference_phones=sum(row["reference_phone_count"] for row in subset),
      relative_error_reduction=-comparison["difference"] / baseline
      if baseline
      else None,
    )
    result[name] = comparison
  return result
