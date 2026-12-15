"""Edit distance, PanPhon feature metrics, and aggregation."""

from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

from .ipa import (
  panphon_segmentation,
  segment_phones,
  unsupported_phones,
  upstream_clean,
)


@dataclass(frozen=True)
class EditCounts:
  substitutions: int
  insertions: int
  deletions: int

  @property
  def errors(self) -> int:
    return self.substitutions + self.insertions + self.deletions


def edit_counts(reference: list[str], hypothesis: list[str]) -> EditCounts:
  """Levenshtein S/I/D counts with upstream-compatible tie ordering."""
  rows, columns = len(hypothesis) + 1, len(reference) + 1
  distance = [[0] * columns for _ in range(rows)]
  for row in range(rows):
    distance[row][0] = row
  for column in range(columns):
    distance[0][column] = column
  for row in range(1, rows):
    for column in range(1, columns):
      cost = 0 if hypothesis[row - 1] == reference[column - 1] else 1
      distance[row][column] = min(
        distance[row - 1][column] + 1,
        distance[row][column - 1] + 1,
        distance[row - 1][column - 1] + cost,
      )
  substitutions = insertions = deletions = 0
  row, column = rows - 1, columns - 1
  while row > 0 or column > 0:
    if (
      row
      and column
      and hypothesis[row - 1] == reference[column - 1]
      and distance[row][column] == distance[row - 1][column - 1]
    ):
      row -= 1
      column -= 1
    elif row and column and distance[row][column] == distance[row - 1][column - 1] + 1:
      substitutions += 1
      row -= 1
      column -= 1
    elif column and distance[row][column] == distance[row][column - 1] + 1:
      deletions += 1
      column -= 1
    else:
      insertions += 1
      row -= 1
  return EditCounts(substitutions, insertions, deletions)


@lru_cache(maxsize=1)
def _distance_calculator():
  import panphon.distance

  return panphon.distance.Distance()


def _feature_distance(reference: str, hypothesis: str) -> float:
  # This ordering matches upstream: feature_edit_distance(hyp, ref). The metric
  # is symmetric for substitutions but the call is retained verbatim.
  return float(_distance_calculator().feature_edit_distance(hypothesis, reference))


def utterance_metrics(reference: str, hypothesis: str, protocol: str) -> dict[str, Any]:
  if protocol == "upstream_compatible":
    ref_normalized, hyp_normalized = (
      upstream_clean(reference),
      upstream_clean(hypothesis),
    )
    ref_tokens, hyp_tokens = (
      panphon_segmentation(reference),
      panphon_segmentation(hypothesis),
    )
    unsupported = sorted(
      set(segment_phones(reference) + segment_phones(hypothesis))
      - set(ref_tokens + hyp_tokens)
    )
    fed: float | None = _feature_distance(ref_normalized, hyp_normalized)
  elif protocol == "phone_aware":
    ref_tokens, hyp_tokens = segment_phones(reference), segment_phones(hypothesis)
    unsupported = unsupported_phones(ref_tokens + hyp_tokens)
    fed = (
      None
      if unsupported
      else _feature_distance("".join(ref_tokens), "".join(hyp_tokens))
    )
    ref_normalized, hyp_normalized = " ".join(ref_tokens), " ".join(hyp_tokens)
  else:
    raise ValueError(f"Unknown evaluation protocol {protocol!r}")

  return _token_metrics(
    ref_tokens,
    hyp_tokens,
    protocol,
    ref_normalized,
    hyp_normalized,
    unsupported,
    fed,
  )


def token_metrics(
  reference: list[str], hypothesis: list[str], *, features: bool = True
) -> dict[str, Any]:
  """Score already-tokenized phones without reconstructing token boundaries."""
  fed = None
  unsupported = []
  unsupported_reference = []
  unsupported_hypothesis = []
  if features:
    vectors = {token: _phone_vector(token) for token in set(reference + hypothesis)}
    unsupported_reference = sorted(
      token for token in set(reference) if vectors[token] is None
    )
    unsupported_hypothesis = sorted(
      token for token in set(hypothesis) if vectors[token] is None
    )
    unsupported = sorted(set(unsupported_reference + unsupported_hypothesis))
    if not unsupported:
      distance = _distance_calculator()
      fed = float(
        distance.min_edit_distance(
          distance.unweighted_deletion_cost,
          distance.unweighted_insertion_cost,
          distance.unweighted_substitution_cost,
          [[]],
          [vectors[token] for token in hypothesis],
          [vectors[token] for token in reference],
        )
      )
  return _token_metrics(
    reference,
    hypothesis,
    "phone_aware",
    " ".join(reference),
    " ".join(hypothesis),
    unsupported,
    fed,
    feature_status=(
      "disabled"
      if not features
      else "unsupported_ipa"
      if unsupported
      else "available"
      if fed is not None
      else "undefined_empty_reference"
    ),
    unsupported_reference=unsupported_reference,
    unsupported_hypothesis=unsupported_hypothesis,
  )


@lru_cache(maxsize=4096)
def _phone_vector(token: str):
  table = _distance_calculator().fm
  if table.ipa_segs(token) == [token]:
    return table.word_to_vector_list(token, numeric=True)[0]
  return None


def _token_metrics(
  ref_tokens,
  hyp_tokens,
  protocol,
  ref_normalized,
  hyp_normalized,
  unsupported,
  fed,
  feature_status=None,
  unsupported_reference=None,
  unsupported_hypothesis=None,
):
  counts = edit_counts(ref_tokens, hyp_tokens)
  denominator = len(ref_tokens)
  return {
    "protocol": protocol,
    "reference_normalized": ref_normalized,
    "hypothesis_normalized": hyp_normalized,
    "reference_tokens": ref_tokens,
    "hypothesis_tokens": hyp_tokens,
    "reference_phone_count": denominator,
    **asdict(counts),
    "errors": counts.errors,
    "per": counts.errors / denominator * 100 if denominator else None,
    "fed": fed,
    "pfer": fed / denominator * 100 if fed is not None and denominator else None,
    "substitution_rate": counts.substitutions / denominator * 100
    if denominator
    else None,
    "insertion_rate": counts.insertions / denominator * 100 if denominator else None,
    "deletion_rate": counts.deletions / denominator * 100 if denominator else None,
    "unsupported_ipa": unsupported,
    "unsupported_reference_ipa": (
      unsupported
      if unsupported_reference is None
      else unsupported_reference
    ),
    "unsupported_hypothesis_ipa": (
      unsupported
      if unsupported_hypothesis is None
      else unsupported_hypothesis
    ),
    "feature_metric_status": feature_status
    or (
      "unsupported_ipa"
      if unsupported
      else "available"
      if fed is not None
      else "undefined_empty_reference"
    ),
  }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
  phones = sum(row["reference_phone_count"] for row in rows)
  substitutions = sum(row["substitutions"] for row in rows)
  insertions = sum(row["insertions"] for row in rows)
  deletions = sum(row["deletions"] for row in rows)
  errors = substitutions + insertions + deletions
  fed_rows = [row for row in rows if row["fed"] is not None]
  fed = sum(row["fed"] for row in fed_rows)
  fed_phones = sum(row["reference_phone_count"] for row in fed_rows)
  unsupported_reference = Counter(
    token
    for row in rows
    for token in row.get("reference_tokens", [])
    if token in row.get("unsupported_reference_ipa", row.get("unsupported_ipa", []))
  )
  unsupported_hypothesis = Counter(
    token
    for row in rows
    for token in row.get("hypothesis_tokens", [])
    if token in row.get("unsupported_hypothesis_ipa", row.get("unsupported_ipa", []))
  )

  def macro(key: str) -> float | None:
    values = [row[key] for row in rows if row[key] is not None]
    return statistics.fmean(values) if values else None

  def rate(value: int) -> float | None:
    return value / phones * 100 if phones else None

  return {
    "utterances": len(rows),
    "reference_phones": phones,
    "substitutions": substitutions,
    "insertions": insertions,
    "deletions": deletions,
    "micro": {
      "per": rate(errors),
      "pfer": fed / fed_phones * 100 if fed_phones else None,
      "fed": fed if fed_rows else None,
      "substitution_rate": rate(substitutions),
      "insertion_rate": rate(insertions),
      "deletion_rate": rate(deletions),
    },
    "macro": {
      "per": macro("per"),
      "pfer": macro("pfer"),
      "fed": macro("fed"),
      "substitution_rate": macro("substitution_rate"),
      "insertion_rate": macro("insertion_rate"),
      "deletion_rate": macro("deletion_rate"),
    },
    "feature_metric_utterances": len(fed_rows),
    "feature_metric_total_utterances": len(rows),
    "feature_metric_reference_phones": fed_phones,
    "feature_metric_total_reference_phones": phones,
    "feature_metric_phone_coverage": fed_phones / phones if phones else None,
    "feature_metric_utterance_coverage": len(fed_rows) / len(rows) if rows else None,
    "feature_metric_status_counts": dict(
      sorted(
        {
          status: sum(
            row.get("feature_metric_status", "legacy_unknown") == status
            for row in rows
          )
          for status in {
            row.get("feature_metric_status", "legacy_unknown") for row in rows
          }
        }.items()
      )
    ),
    "unsupported_ipa": sorted(
      {symbol for row in rows for symbol in row["unsupported_ipa"]}
    ),
    "unsupported_reference_ipa": sorted(unsupported_reference),
    "unsupported_hypothesis_ipa": sorted(unsupported_hypothesis),
    "unsupported_reference_frequencies": dict(sorted(unsupported_reference.items())),
    "unsupported_hypothesis_frequencies": dict(
      sorted(unsupported_hypothesis.items())
    ),
    "feature_metric_exclusions": [
      {
        "utt_id": row.get("utt_id"),
        "reason": row.get("feature_metric_status", "legacy_unknown"),
        "unsupported_reference_ipa": row.get(
          "unsupported_reference_ipa", row.get("unsupported_ipa", [])
        ),
        "unsupported_hypothesis_ipa": row.get(
          "unsupported_hypothesis_ipa", row.get("unsupported_ipa", [])
        ),
      }
      for row in rows
      if row.get("fed") is None
    ],
  }
