"""Conservative, provenance-preserving recovery of evaluation references."""

from __future__ import annotations

import argparse
import json
import unicodedata
from dataclasses import replace
from pathlib import Path

from src.artifacts import atomic_write_json, atomic_write_text
from src.config import file_sha256
from src.datasets.manifest import ManifestRecord, load_manifest
from src.evaluation.ipa import segment_phones

RECOVERY_SCHEMA_VERSION = 1


def recover_record(record: ManifestRecord) -> ManifestRecord:
  if record.reference_ipa is not None:
    return replace(record, recovery_status="unchanged")
  candidate, rule = None, None
  if record.source_annotation and segment_phones(record.source_annotation):
    candidate, rule = record.source_annotation, "source_annotation_exact"
  elif record.original_phone_tokens and all(record.original_phone_tokens):
    candidate, rule = (
      " ".join(record.original_phone_tokens),
      "original_phone_tokens_exact",
    )
  if candidate is None:
    return replace(record, recovery_status="unrecovered")
  normalized = unicodedata.normalize("NFD", candidate).replace("g", "ɡ").strip()
  if normalized != candidate:
    rule += "+unicode_nfd_ascii_g"
  return replace(
    record,
    reference_ipa=normalized,
    original_reference_ipa=record.reference_ipa,
    recovery_rule=rule,
    recovery_status="recovered",
    annotation_provenance=(record.annotation_provenance or "")
    + f"; AcousticXEUS recovery schema {RECOVERY_SCHEMA_VERSION}: {rule}",
  )


def recover_manifest(
  source: str | Path, output: str | Path, *, dry_run: bool = False
) -> dict[str, object]:
  source_path, output_path = Path(source), Path(output)
  records = load_manifest(source_path, validate_paths=False)
  recovered = [recover_record(record) for record in records]
  payload = "".join(
    json.dumps(record.to_dict(), ensure_ascii=False) + "\n" for record in recovered
  )
  summary: dict[str, object] = {
    "schema_version": RECOVERY_SCHEMA_VERSION,
    "dry_run": dry_run,
    "source_manifest": str(source_path),
    "source_manifest_sha256": file_sha256(source_path),
    "utterances": len(records),
    "recovered": sum(record.recovery_status == "recovered" for record in recovered),
    "unchanged": sum(record.recovery_status == "unchanged" for record in recovered),
    "unrecovered": sum(record.recovery_status == "unrecovered" for record in recovered),
    "rules": sorted(
      {record.recovery_rule for record in recovered if record.recovery_rule}
    ),
  }
  if not dry_run:
    if output_path.resolve() == source_path.resolve():
      raise ValueError("Recovery output must not overwrite the frozen source manifest")
    atomic_write_text(output_path, payload)
    summary["corrected_manifest_sha256"] = file_sha256(output_path)
    atomic_write_json(output_path.with_suffix(".recovery.json"), summary)
  return summary


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--manifest", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--dry-run", action="store_true")
  args = parser.parse_args()
  print(
    json.dumps(
      recover_manifest(args.manifest, args.output, dry_run=args.dry_run), indent=2
    )
  )


if __name__ == "__main__":
  main()
