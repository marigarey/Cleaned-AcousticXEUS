"""Conservative articulatory descriptions and substitution error summaries."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from typing import Any

from src.evaluation.alignment import align_phones


def _value(features: Any, name: str) -> int | None:
  try:
    value = int(features[name])
  except (KeyError, TypeError, ValueError):
    return None
  return value if value in {-1, 0, 1} else None


def _binary(features: Any, name: str, positive: str, negative: str) -> str | None:
  value = _value(features, name)
  return positive if value == 1 else negative if value == -1 else None


@lru_cache(maxsize=1)
def _feature_table():
  import panphon

  return panphon.FeatureTable()


def describe_phone(phone: str) -> dict[str, str | bool | None]:
  """Map one exact PanPhon segment to interpretable values; unknown stays unknown."""
  table = _feature_table()
  if table.ipa_segs(phone) != [phone]:
    return {"supported": False, "phone": phone}
  features = table.fts(phone)
  syl, son, cons, cont = (
    _value(features, key) for key in ("syl", "son", "cons", "cont")
  )
  if syl == 1:
    manner = "vowel"
  elif _value(features, "nas") == 1:
    manner = "nasal"
  elif _value(features, "lat") == 1 and cont == 1:
    manner = "lateral_approximant"
  elif _value(features, "lat") == 1:
    manner = "lateral"
  elif _value(features, "delrel") == 1:
    manner = "affricate"
  elif cons == 1 and cont == -1:
    manner = "stop"
  elif cons == 1 and cont == 1 and son == -1:
    manner = "fricative"
  elif son == 1 and cont == 1:
    manner = "approximant"
  else:
    manner = None

  lab, cor, ant, distr = (
    _value(features, key) for key in ("lab", "cor", "ant", "distr")
  )
  if lab == 1:
    place = "labial"
  elif cor == 1 and ant == 1:
    place = "dental_alveolar"
  elif cor == 1 and ant == -1 and distr == 1:
    place = "postalveolar"
  elif cor == 1:
    place = "coronal"
  elif _value(features, "hi") == 1 and _value(features, "back") == 1:
    place = "velar"
  elif _value(features, "back") == 1:
    place = "dorsal"
  else:
    place = None

  hi, lo, back = (_value(features, key) for key in ("hi", "lo", "back"))
  height = None
  if syl == 1:
    height = (
      "high" if hi == 1 else "low" if lo == 1 else "mid" if hi == lo == -1 else None
    )
  backness = None
  if syl == 1:
    backness = (
      "back"
      if back == 1
      else "front"
      if back == -1
      else "central"
      if back == 0
      else None
    )
  return {
    "supported": True,
    "phone": phone,
    "manner": manner,
    "place": place,
    "voicing": _binary(features, "voi", "voiced", "voiceless"),
    "nasality": _binary(features, "nas", "nasal", "oral"),
    "continuancy": _binary(features, "cont", "continuant", "noncontinuant"),
    "laterality": _binary(features, "lat", "lateral", "central"),
    "aspiration": _binary(features, "sg", "aspirated", "unaspirated"),
    "vowel_height": height,
    "vowel_backness": backness,
    "vowel_rounding": _binary(features, "round", "rounded", "unrounded")
    if syl == 1
    else None,
    "length": "long"
    if _value(features, "long") == 1 or "ː" in phone
    else "short"
    if _value(features, "long") == -1
    else None,
    "secondary_articulation": next(
      (mark for mark in ("ʲ", "ʷ", "ˠ", "ˤ") if mark in phone), None
    ),
    "airstream": _binary(features, "velaric", "click", "pulmonic"),
  }


DIMENSIONS = (
  "manner",
  "place",
  "voicing",
  "nasality",
  "continuancy",
  "laterality",
  "aspiration",
  "vowel_height",
  "vowel_backness",
  "vowel_rounding",
  "length",
  "secondary_articulation",
  "airstream",
)


def articulatory_confusions(substitutions: list[tuple[str, str]]) -> dict[str, Any]:
  matrices: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
  changed, comparable = Counter(), Counter()
  unsupported = Counter()
  for reference, prediction in substitutions:
    left, right = describe_phone(reference), describe_phone(prediction)
    if not left.get("supported") or not right.get("supported"):
      unsupported.update((reference, prediction))
      continue
    for dimension in DIMENSIONS:
      source, target = left.get(dimension), right.get(dimension)
      if source is None or target is None:
        continue
      comparable[dimension] += 1
      matrices[dimension][(str(source), str(target))] += 1
      changed[dimension] += int(source != target)
  return {
    "dimensions": {
      dimension: {
        "comparable_substitutions": comparable[dimension],
        "changed": changed[dimension],
        "changed_rate": changed[dimension] / comparable[dimension]
        if comparable[dimension]
        else None,
        "confusion_matrix": [
          {"reference": source, "prediction": target, "count": count}
          for (source, target), count in sorted(matrices[dimension].items())
        ],
      }
      for dimension in DIMENSIONS
    },
    "unsupported_phones": dict(sorted(unsupported.items())),
  }


def feature_error_analysis(
  sequences: list[tuple[list[str], list[str]]],
) -> dict[str, Any]:
  """Summarize interpretable feature errors over deterministic phone alignments.

  A substitution contributes a feature error only when that dimension is
  defined for both phones and its values differ. A deletion contributes one
  missing feature value when the reference dimension is defined; an insertion
  contributes one excess value when the predicted dimension is defined.
  Unsupported phones and undefined dimensions stay explicit and are never
  coerced to approximate phones or silently removed.
  """
  counts: dict[str, Counter[str]] = defaultdict(Counter)
  matrices: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
  unsupported = Counter()
  operations = Counter()
  phone_confusions = Counter()
  category_transitions = Counter()
  for reference, hypothesis in sequences:
    for step in align_phones(reference, hypothesis):
      operations[step.operation] += 1
      left = (
        describe_phone(step.reference_phone)
        if step.reference_phone is not None
        else None
      )
      right = (
        describe_phone(step.predicted_phone)
        if step.predicted_phone is not None
        else None
      )
      if left is not None and not left.get("supported"):
        unsupported[step.reference_phone] += 1
      if right is not None and not right.get("supported"):
        unsupported[step.predicted_phone] += 1
      phone_confusions[
        (
          step.reference_phone or "<insertion>",
          step.predicted_phone or "<deletion>",
          step.operation,
        )
      ] += 1
      left_category = (
        "vowel"
        if left and left.get("manner") == "vowel"
        else "consonant"
        if left and left.get("supported")
        else "missing_or_unsupported"
      )
      right_category = (
        "vowel"
        if right and right.get("manner") == "vowel"
        else "consonant"
        if right and right.get("supported")
        else "missing_or_unsupported"
      )
      category_transitions[(left_category, right_category, step.operation)] += 1
      for dimension in DIMENSIONS:
        source = left.get(dimension) if left and left.get("supported") else None
        target = right.get(dimension) if right and right.get("supported") else None
        if source is not None:
          counts[dimension]["reference_values"] += 1
        if target is not None:
          counts[dimension]["hypothesis_values"] += 1
        if step.operation in {"match", "substitution"}:
          if source is None or target is None:
            counts[dimension]["undefined_aligned_pairs"] += 1
            continue
          counts[dimension]["comparable_aligned_pairs"] += 1
          counts[dimension]["changed_substitutions"] += int(source != target)
          matrices[dimension][(str(source), str(target))] += 1
        elif step.operation == "deletion" and source is not None:
          counts[dimension]["deletions"] += 1
        elif step.operation == "insertion" and target is not None:
          counts[dimension]["insertions"] += 1

  dimensions = {}
  for dimension in DIMENSIONS:
    row = counts[dimension]
    errors = (
      row["changed_substitutions"] + row["deletions"] + row["insertions"]
    )
    denominator = row["reference_values"]
    dimensions[dimension] = {
      **dict(row),
      "errors": errors,
      "error_rate": errors / denominator if denominator else None,
      "confusion_matrix": [
        {"reference": source, "prediction": target, "count": count}
        for (source, target), count in sorted(matrices[dimension].items())
      ],
    }
  return {
    "definition": (
      "changed comparable substitutions + deletions with a defined reference "
      "value + insertions with a defined predicted value, divided by defined "
      "reference values"
    ),
    "phone_alignment_operations": dict(operations),
    "phone_confusion_matrix": [
      {
        "reference": reference,
        "prediction": prediction,
        "operation": operation,
        "count": count,
      }
      for (reference, prediction, operation), count in sorted(
        phone_confusions.items()
      )
    ],
    "category_transitions": [
      {
        "reference_category": reference,
        "prediction_category": prediction,
        "operation": operation,
        "count": count,
      }
      for (reference, prediction, operation), count in sorted(
        category_transitions.items()
      )
    ],
    "dimensions": dimensions,
    "unsupported_phones": dict(sorted(unsupported.items())),
  }
