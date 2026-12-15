"""IPA inventory compatibility audit without dropping unsupported phones."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from src.artifacts import atomic_write_json
from src.datasets.manifest import load_manifest
from src.evaluation.ipa import segment_phones
from src.evaluation.metrics import aggregate, utterance_metrics


def _load_inventory(path: str | Path) -> set[str]:
  source = Path(path)
  if source.suffix == ".json":
    value = json.loads(source.read_text(encoding="utf-8"))
    return set(value if isinstance(value, list) else value.keys())
  return {
    line.split()[0]
    for line in source.read_text(encoding="utf-8").splitlines()
    if line.strip()
  }


def audit_inventories(
  manifest: str | Path,
  *,
  phoneticxeus: set[str],
  allosaurus: set[str],
  predicted_phones: Counter[str] | None = None,
  additional_inventories: dict[str, set[str]] | None = None,
  prediction_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
  import panphon

  source, evaluation = Counter(), Counter()
  for record in load_manifest(manifest, validate_paths=False):
    source.update(segment_phones(record.source_annotation or ""))
    evaluation.update(segment_phones(record.reference_ipa or ""))
  table = panphon.FeatureTable()
  predicted = predicted_phones or Counter()
  inventories = {
    "phoneticxeus": phoneticxeus,
    "allosaurus": allosaurus,
    **(additional_inventories or {}),
  }
  all_phones = sorted(
    set(source) | set(evaluation) | set(predicted) | set().union(*inventories.values())
  )
  rows = []
  for phone in all_phones:
    panphon_supported = table.ipa_segs(phone) == [phone]
    rows.append(
      {
        "phone": phone,
        "nfd": unicodedata.normalize("NFD", phone),
        "nfc": unicodedata.normalize("NFC", phone),
        "unicode_normalization_differs": unicodedata.normalize("NFD", phone) != phone,
        "source_count": source[phone],
        "evaluation_reference_count": evaluation[phone],
        "prediction_count": predicted[phone],
        **{
          f"in_{name}_vocabulary": phone in inventory
          for name, inventory in inventories.items()
        },
        "panphon_supported": panphon_supported,
        "multi_character": len(phone) > 1,
        "has_tie_bar": any(mark in phone for mark in ("͡", "͜")),
        "has_length": "ː" in phone,
        "has_stress": any(mark in phone for mark in ("ˈ", "ˌ")),
        "has_tone": any(mark in phone for mark in "˥˦˧˨˩"),
        "is_click": any(mark in phone for mark in "ǀǁǂǃʘ"),
      }
    )
  reference_tokens = sum(evaluation.values())
  feature_tokens = sum(
    count for phone, count in evaluation.items() if table.ipa_segs(phone) == [phone]
  )
  sensitivity = {}
  if prediction_records:
    for name, inventory in inventories.items():
      metrics = []
      excluded_tokens = 0
      for row in prediction_records:
        reference = segment_phones(row.get("reference_ipa") or "")
        retained = [phone for phone in reference if phone in inventory]
        excluded_tokens += len(reference) - len(retained)
        prediction = row.get("prediction_ipa") or row.get("processed_ipa") or ""
        metrics.append(utterance_metrics(" ".join(retained), prediction, "phone_aware"))
      sensitivity[name] = {
        "metrics": aggregate(metrics),
        "excluded_reference_tokens": excluded_tokens,
        "status": "secondary_sensitivity_only",
      }
  return {
    "inventories": {
      "source_types": len(source),
      "evaluation_reference_types": len(evaluation),
      "phoneticxeus_types": len(phoneticxeus),
      "allosaurus_types": len(allosaurus),
      **{
        f"{name}_types": len(value)
        for name, value in (additional_inventories or {}).items()
      },
    },
    "unsupported_reference_by_recognizer": {
      name: sorted(set(evaluation) - inventory)
      for name, inventory in inventories.items()
    },
    "reference_token_coverage_by_recognizer": {
      name: (
        sum(count for phone, count in evaluation.items() if phone in inventory)
        / reference_tokens
        if reference_tokens
        else None
      )
      for name, inventory in inventories.items()
    },
    "primary_metric_policy": "Unsupported reference phones remain in primary metrics.",
    "inventory_adjusted_policy": (
      "Any inventory-adjusted result is a secondary sensitivity analysis only."
    ),
    "inventory_adjusted_sensitivity": sensitivity,
    "unsupported_ipa_diacritics": sorted(
      {
        character
        for phone in evaluation
        if table.ipa_segs(phone) != [phone]
        for character in phone
        if unicodedata.combining(character)
      }
    ),
    "unsupported_reference_phones": sorted(
      phone for phone in evaluation if table.ipa_segs(phone) != [phone]
    ),
    "unsupported_predicted_phones": sorted(
      phone for phone in predicted if table.ipa_segs(phone) != [phone]
    ),
    "feature_metric_reference_tokens": feature_tokens,
    "strict_per_reference_tokens": reference_tokens,
    "feature_metric_token_coverage": feature_tokens / reference_tokens
    if reference_tokens
    else None,
    "phones": rows,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--manifest", required=True)
  parser.add_argument("--phoneticxeus-vocabulary", required=True)
  parser.add_argument("--allosaurus-vocabulary", required=True)
  parser.add_argument("--wav2ipa-vocabulary")
  parser.add_argument("--predictions")
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  predicted = Counter()
  prediction_records = []
  if args.predictions:
    for line in Path(args.predictions).read_text(encoding="utf-8").splitlines():
      if line.strip():
        row = json.loads(line)
        prediction_records.append(row)
        value = row.get("prediction_ipa") or row.get("processed_ipa") or ""
        predicted.update(segment_phones(value))
  report = audit_inventories(
    args.manifest,
    phoneticxeus=_load_inventory(args.phoneticxeus_vocabulary),
    allosaurus=_load_inventory(args.allosaurus_vocabulary),
    predicted_phones=predicted,
    additional_inventories=(
      {"wav2ipa": _load_inventory(args.wav2ipa_vocabulary)}
      if args.wav2ipa_vocabulary
      else None
    ),
    prediction_records=prediction_records,
  )
  atomic_write_json(args.output, report)


if __name__ == "__main__":
  main()
