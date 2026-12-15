"""Verified supervision, admission, and deterministic pilot quotas."""

from collections import Counter, defaultdict, deque
from itertools import islice

from src.artifacts import sha256_json
from src.evaluation.ipa import phone_aware_normalize, segment_phones
from src.phase3.training import ctc_target

COHORTS = ("full_utterance", "known_span")


def supervision_findings(row):
  intervals = row["intervals"]
  rate = row["source_sample_rate"]
  duration = row["duration_sec"]
  starts = [0.0, *(item["end_sec"] for item in intervals)]
  ends = [*(item["start_sec"] for item in intervals), duration]
  edges = list(zip(starts, ends, strict=True))
  gap = any(round(end * rate) > round(start * rate) for start, end in edges)
  precision = any(
    abs(start - end) > 1e-8 and round(start * rate) == round(end * rate)
    for start, end in edges
  )
  phones = [item["phone"] for item in intervals if item["kind"] == "known"]
  reference = row.get("reference_ipa")
  categories = row.get("archived_interval_categories") or []
  findings = {
    "verified_silence_or_pause": "silence" in categories,
    "verified_other_nonphone": bool({"noise", "artifact"} & set(categories)),
    "unscored_without_category": not categories
    and any(item["kind"] == "unscored" for item in intervals),
    "unknown_phone_intervals": any(item["kind"] == "unknown" for item in intervals),
    "unannotated_gaps": gap,
    "same_native_sample_timestamp_rounding": precision,
    "inconsistent_transcript": bool(reference and segment_phones(reference) != phones),
    "no_known_phones": not phones,
  }
  reasons = [
    key
    for key in (
      "unknown_phone_intervals",
      "unannotated_gaps",
      "inconsistent_transcript",
      "no_known_phones",
    )
    if findings[key]
  ]
  findings["complete_known_phone_sequence"] = not reasons
  findings["previous_policy_full_utterance"] = not reasons and all(
    end - start <= 1e-8 for start, end in edges
  )
  return findings, reasons


def stratified_sample(records, limit, seed):
  if limit is None or limit >= len(records):
    return list(records)
  if limit < 0:
    raise ValueError("Example quotas must be nonnegative")
  grouped = defaultdict(lambda: defaultdict(list))
  for row in records:
    grouped[row["language"]][row["recording_cluster"]].append(row)

  def ordered(items):
    return sorted(items, key=lambda key: sha256_json([seed, key]))

  def interleave(queues):
    pending = deque(queues)
    while pending:
      queue = pending.popleft()
      try:
        yield next(queue)
      except StopIteration:
        continue
      pending.append(queue)

  def language_queue(clusters):
    return interleave(
      iter(
        sorted(clusters[cluster], key=lambda row: sha256_json([seed, row["utt_id"]]))
      )
      for cluster in ordered(clusters)
    )

  queues = (language_queue(grouped[language]) for language in ordered(grouped))
  return list(islice(interleave(queues), limit))


def cohort_summary(records):
  phones = Counter(
    phone_aware_normalize(phone) for row in records for phone in row["reference"]
  )
  return {
    "examples": len(records),
    "independent_recording_clusters": len(
      {row["recording_cluster"] for row in records}
    ),
    "languages": dict(sorted(Counter(row["language"] for row in records).items())),
    "phone_types": len(phones),
    "target_phone_count": sum(phones.values()),
    "phone_counts": dict(sorted(phones.items())),
    "audio_hours": sum(row["duration_sec"] for row in records) / 3600,
  }


def admit_training(records, frame_counts, vocabulary, blank_id, limits, seed):
  admitted = []
  reports = {}
  token_matches = Counter(
    phone_aware_normalize(phone)
    for index, phone in enumerate(vocabulary)
    if index != blank_id and not phone.startswith("<")
  )
  for cohort in COHORTS:
    candidates = [row for row in records if row["cohort"] == cohort]
    eligible = []
    rejected = Counter()
    unsupported = Counter()
    ambiguous = Counter()
    vocabulary_compatible = 0
    for row in candidates:
      frames = frame_counts[row["utt_id"]]
      _, reason = ctc_target(row["reference"], vocabulary, blank_id, frames)
      if reason == "unsupported_or_ambiguous_phone":
        for phone in row["reference"]:
          matches = token_matches[phone_aware_normalize(phone)]
          if matches == 0:
            unsupported[phone] += 1
          elif matches > 1:
            ambiguous[phone] += 1
      elif reason != "empty_or_unknown_target":
        vocabulary_compatible += 1
      if reason:
        rejected[reason] += 1
      else:
        eligible.append(row)
    selected = stratified_sample(eligible, limits.get(cohort), seed)
    admitted.extend(selected)
    reports[cohort] = {
      "requested_limit": limits.get(cohort),
      "candidate_examples": len(candidates),
      "vocabulary_compatible_examples": vocabulary_compatible,
      "ctc_feasible_examples": len(eligible),
      "rejected_by_reason": dict(rejected),
      "unsupported_phone_counts": dict(sorted(unsupported.items())),
      "ambiguous_phone_counts": dict(sorted(ambiguous.items())),
      "eligible": cohort_summary(eligible),
      "eligible_frames": sum(frame_counts[row["utt_id"]] for row in eligible),
      "admitted": cohort_summary(selected),
      "admitted_frames": sum(frame_counts[row["utt_id"]] for row in selected),
    }
  return admitted, reports


def evaluation_sample(records, limit, seed):
  if limit is None or len(records) <= limit:
    return records
  if limit < 1:
    raise ValueError("Evaluation quotas must be positive")
  groups = [[row for row in records if row["cohort"] == name] for name in COHORTS]
  if limit < 2 and all(groups):
    raise ValueError("Evaluation quota must fit both supervision cohorts")
  full = min(len(groups[0]), max((limit + 1) // 2, limit - len(groups[1])))
  return stratified_sample(groups[0], full, seed) + stratified_sample(
    groups[1], limit - full, seed
  )
