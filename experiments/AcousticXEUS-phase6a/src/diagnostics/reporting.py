"""Integrated Phase 2 summary and deliberately conditional Phase 3 assessment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.artifacts import atomic_write_json


def build_summary(artifacts: dict[str, str]) -> dict[str, Any]:
  loaded, missing = {}, []
  for name, path in artifacts.items():
    source = Path(path)
    if source.is_file():
      loaded[name] = json.loads(source.read_text(encoding="utf-8"))
    else:
      missing.append(name)
  criteria = {
    "acoustic_feature_augmentation": (
      "pending acoustic probe and error-correlation evidence"
    ),
    "articulatory_supervision": "pending controlled articulatory probe/error evidence",
    "temporal_refinement": "pending deletion-by-duration analysis",
    "reliability_aware_gating": "pending error-by-feature-reliability analysis",
    "multilingual_inventory_work": "pending language and inventory audit",
    "compression_or_distillation": (
      "pending representation quality and hardware profiles"
    ),
    "evaluation_correction_first": (
      "pending annotation recovery and official reproduction"
    ),
  }
  return {
    "schema_version": 1,
    "artifacts": loaded,
    "missing_required_artifacts": missing,
    "experiments_complete": not missing,
    "phase3_decision": "insufficient_evidence"
    if missing
    else "requires_manual_synthesis",
    "decision_criteria": criteria,
    "methodological_limitations": [
      "Implementation and smoke tests do not constitute completed Phase 2 experiments.",
      "Probe accessibility does not establish use by the frozen recognition head.",
      "Acoustic associations are correlational, not causal.",
      "Published-value comparisons require verified membership, revision, "
      "normalization, and aggregation.",
    ],
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--artifact", action="append", required=True, help="NAME=PATH")
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  artifacts = dict(value.split("=", 1) for value in args.artifact)
  report = build_summary(artifacts)
  atomic_write_json(args.output, report)
  print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
  main()
