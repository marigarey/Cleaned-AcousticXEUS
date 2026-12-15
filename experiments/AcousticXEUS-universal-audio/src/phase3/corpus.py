"""Build disjoint development cohorts from Phase 2 verified supervision."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from src.artifacts import sha256_json
from src.config import load_toml
from src.datasets.partial_reference import Interval, known_runs
from src.evaluation.ipa import segment_phones
from src.probes.corpus import _source_rows, resolve_sources

IDENTITIES = (
  "recording_id",
  "source_recording_sha256",
  "audio_sha256",
  "decoded_pcm_fingerprint",
)


def linked_components(rows: list[dict]) -> list[list[dict]]:
  """Connect all aliases, including rows with unknown or protected supervision."""
  parents = list(range(len(rows)))
  aliases = {}

  def root(index):
    while parents[index] != index:
      parents[index] = parents[parents[index]]
      index = parents[index]
    return index

  for index, row in enumerate(rows):
    if any(not row.get(key) for key in IDENTITIES):
      raise ValueError("Missing verified recording, source, or clip audio identity")
    keys = [(key, row[key]) for key in IDENTITIES]
    keys.append(("utt_id", row["utt_id"]))
    if row["speaker_reliable"]:
      keys.append(("speaker_id", row["speaker_id"]))
    for key in keys:
      parents[root(index)] = root(aliases.setdefault(key, index))
  groups = defaultdict(list)
  for index, row in enumerate(rows):
    groups[root(index)].append(row)
  return list(groups.values())


def examples(
  row: dict, *, force_known_spans: bool = False, verified_coverage: bool = False
) -> list[dict]:
  """Only fully known utterances or contiguous, independently cropped known runs."""
  intervals = [Interval(**item) for item in row["intervals"]]
  tokens = [item.phone for item in intervals if item.kind == "known"]
  common = {
    key: row[key]
    for key in (
      "utt_id",
      "audio_path",
      "audio_sha256",
      "recording_id",
      "recording_cluster",
      "language",
      "duration_sec",
      "source_sample_rate",
    )
    if key in row
  }
  if row["source_kind"] == "recovered":
    return [{**common, "cohort": "known_span", "reference": tokens}]
  reference = row.get("reference_ipa")
  covered = (
    intervals
    and intervals[0].start_sec <= 1e-8
    and intervals[-1].end_sec >= row["duration_sec"] - 1e-8
    and all(
      b.start_sec - a.end_sec <= 1e-8
      for a, b in zip(intervals[:-1], intervals[1:], strict=True)
    )
  )
  if (
    not force_known_spans
    and tokens
    and (reference or covered or verified_coverage)
    and all(item.kind != "unknown" for item in intervals)
    and (not reference or segment_phones(reference) == tokens)
  ):
    return [{**common, "cohort": "full_utterance", "reference": tokens}]
  result = []
  rate = row["source_sample_rate"]
  for index, run in enumerate(known_runs(intervals)):
    first = round(run[0].start_sec * rate)
    last = round(run[-1].end_sec * rate)
    if last <= first:
      continue
    result.append(
      {
        **common,
        "utt_id": f"{row['utt_id']}::known-{index}",
        "cohort": "known_span",
        "native_crop": [first, last],
        "duration_sec": (last - first) / rate,
        "reference": [item.phone for item in run],
      }
    )
  return result


def split_development(rows: list[dict], *, seed: int, fraction: float, limit=None):
  if not 0 < fraction < 1:
    raise ValueError("Calibration fraction must be between zero and one")
  groups = []
  excluded = Counter()
  for group in linked_components(rows):
    if any(
      row["source_kind"] in {"protect", "recovered"} or row.get("split") == "test"
      for row in group
    ):
      excluded["protected_component_rows"] += len(group)
      continue
    cluster = sha256_json(sorted({row["source_recording_sha256"] for row in group}))
    selected = [
      example
      for row in group
      for example in examples(
        {
          **row,
          "recording_cluster": cluster,
        }
      )
    ]
    excluded["parents_without_known_targets"] += len(
      {row["utt_id"] for row in group}
      - {item["utt_id"].rsplit("::known-", 1)[0] for item in selected}
    )
    if selected:
      groups.append((cluster, selected))
  groups.sort(key=lambda pair: sha256_json([seed, pair[0]]))
  if len(groups) < 2:
    raise ValueError("Need at least two unprotected supervised identity components")
  cut = max(1, min(len(groups) - 1, round(len(groups) * fraction)))
  result = {}
  for name, partition in zip(
    ("calibration", "development"), (groups[:cut], groups[cut:]), strict=True
  ):
    flattened = [item for _, group in partition for item in group]
    flattened.sort(key=lambda item: sha256_json([seed, item["utt_id"]]))
    if limit:
      # Keep both supervision cohorts when each is available in a pilot.
      buckets = [
        [item for item in flattened if item["cohort"] == cohort][:limit]
        for cohort in ("full_utterance", "known_span")
      ]
      flattened = buckets[0] + buckets[1]
    if len({item["utt_id"] for item in flattened}) != len(flattened):
      raise ValueError("Duplicate eligible example IDs")
    result[name] = flattened
  return result, dict(excluded)


def load_verified_corpus(recipe_path: Path, *, frozen_only=False):
  recipe = load_toml(recipe_path)
  for source in recipe["sources"]:
    for key, value in source.items():
      if isinstance(value, str):
        source[key] = os.path.expandvars(value)
  raw = recipe["sources"]
  if frozen_only:
    recipe["sources"] = [s for s in raw if s["kind"] in {"protect", "recovered"}]
  sources = resolve_sources(recipe, recipe_path.parent.resolve())
  protected = {s["input_sha256"]["manifest"] for s in sources if s["kind"] == "protect"}
  recovered = [s for s in sources if s["kind"] == "recovered"]
  if (
    not protected
    or not recovered
    or any(s["input_sha256"]["frozen_parent"] not in protected for s in recovered)
  ):
    raise ValueError(
      "Supply the complete frozen parent export and verified recovered spans"
    )
  if not frozen_only and not any(s["kind"] == "archive" for s in sources):
    raise ValueError("Supply a non-test wav2ipa supervision archive")
  rows = [
    {**asdict(record), **row}
    for source in sources
    for record, row in _source_rows(source)
  ]
  identities = [{"kind": s["kind"], **s["input_sha256"]} for s in sources]
  return rows, identities
