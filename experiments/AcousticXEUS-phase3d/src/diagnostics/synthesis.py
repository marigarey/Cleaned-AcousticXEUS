"""Synthesize Phase 2 evidence without merging incompatible memberships."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.artifacts import atomic_write_json, atomic_write_text
from src.config import file_sha256, load_toml

PRIORITIES = [
  (
    "Adaptive CTC blank calibration",
    ("deletion_analysis", "intermediate_ctc", "robustness"),
    (
      "Reduce deletion/empty-output failures when blank dominance is "
      "condition-dependent."
    ),
    "low to moderate",
    (
      "Calibrate blank bias on independent development data; freeze and evaluate "
      "once on test."
    ),
    "high",
  ),
  (
    "Intermediate-head fusion",
    ("intermediate_ctc",),
    "Recover complementary phone evidence available at intermediate CTC heads.",
    "moderate",
    "Compare fixed and learned head fusion on development data against the final head.",
    "high",
  ),
  (
    "Multi-layer representation fusion",
    ("representation_probes", "acoustic_correlations"),
    "Expose layer-complementary phonetic and acoustic information to decoding.",
    "moderate",
    "Train a small fusion module on an independent development split.",
    "medium",
  ),
  (
    "Frontend acoustic connections",
    ("context_experiments", "robustness", "acoustic_correlations"),
    "Retain local acoustic cues that weaken through the encoder.",
    "moderate",
    "Add a controlled frontend skip connection and ablate it on development data.",
    "medium",
  ),
  (
    "Explicit acoustic encoders",
    ("acoustic_correlations", "robustness"),
    "Model systematic pitch, formant, intensity, or rate sensitivity explicitly.",
    "high",
    "Compare a compact acoustic branch with a parameter-matched control.",
    "low",
  ),
  (
    "Boundary-aware temporal refinement",
    ("boundary_analysis", "context_experiments"),
    "Reduce boundary-localized substitutions and deletions.",
    "moderate",
    "Evaluate a boundary auxiliary objective on development recordings.",
    "high",
  ),
  (
    "Articulatory auxiliary supervision",
    ("phonetic_errors", "inventory"),
    "Share statistical strength across phones with related articulatory features.",
    "moderate",
    "Add feature prediction losses and compare rare-phone recall on development data.",
    "medium",
  ),
  (
    "Acoustic normalization",
    ("normalization_controls", "robustness"),
    "Stabilize nuisance acoustic variation when controls show a causal sensitivity.",
    "low",
    "Pre-register normalization variants and select only on development data.",
    "high",
  ),
  (
    "Early-exit inference",
    ("intermediate_ctc", "profiling"),
    "Trade computation for accuracy when intermediate heads are sufficiently reliable.",
    "low to moderate; potentially lower inference cost",
    "Measure true truncated execution, not heads observed during a full forward pass.",
    "medium",
  ),
]


def _artifact(item: dict[str, Any], variables: dict[str, str]) -> dict[str, Any]:
  path = Path(str(item["path"]).format_map(variables)).expanduser()
  base = {
    "path": str(path),
    "membership": item.get("membership", "unspecified"),
    "model_identity": item.get("model_identity", "unspecified"),
    "evaluation_protocol": item.get("evaluation_protocol", "unspecified"),
    "limitations": list(item.get("limitations", [])),
    "required": bool(item.get("required", False)),
  }
  if not path.is_file():
    return {**base, "completion_status": "pending", "evidence": None}
  try:
    value = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError) as exc:
    return {
      **base,
      "completion_status": "invalid",
      "evidence": None,
      "error": f"{type(exc).__name__}: {exc}",
    }
  status = value.get("status", "completed") if isinstance(value, dict) else "completed"
  return {
    **base,
    "completion_status": status,
    "artifact_sha256": file_sha256(path),
    "statistical_uncertainty": item.get("statistical_uncertainty", "see artifact"),
    "evidence": (
      {
        key: value[key]
        for key in (
          "schema",
          "status",
          "completion_status",
          "model",
          "metric_protocol",
          "utterances",
          "micro",
          "summary",
          "counts",
        )
        if key in value
      }
      if isinstance(value, dict)
      else {"artifact_type": type(value).__name__}
    ),
  }


def synthesize(
  config_path: str | Path, overrides: dict[str, str] | None = None
) -> dict[str, Any]:
  config = load_toml(config_path)
  variables = {key: str(value) for key, value in config.get("variables", {}).items()}
  variables.update(overrides or {})
  experiments = {
    name: _artifact(item, variables)
    for name, item in config.get("evidence", {}).items()
  }
  required_incomplete = [
    name
    for name, item in experiments.items()
    if item["required"] and item["completion_status"] != "completed"
  ]
  priorities = []
  for title, evidence_names, benefit, cost, experiment, priority in PRIORITIES:
    available = [
      name
      for name in evidence_names
      if experiments.get(name, {}).get("completion_status") == "completed"
    ]
    pending = [name for name in evidence_names if name not in available]
    priorities.append(
      {
        "modification": title,
        "motivating_evidence": available,
        "pending_evidence": pending,
        "evidence_strength": (
          "diagnostic association; causal architectural benefit is unproven"
          if available
          else "insufficient; motivating diagnostics are pending"
        ),
        "expected_benefit": benefit,
        "potential_computational_cost": cost,
        "controlled_experiment": experiment,
        "implementation_priority": priority if available else "defer",
        "guardrail": (
          "Probe accessibility is not proof of recognition improvement. Do not tune "
          "on frozen test results; reserve independent development data."
        ),
      }
    )
  return {
    "schema": "phase2-diagnostic-synthesis-v1",
    "config_sha256": file_sha256(config_path),
    "completion_status": "incomplete" if required_incomplete else "completed",
    "required_incomplete": required_incomplete,
    "experiments": experiments,
    "phase3_priorities": priorities,
    "comparison_guardrail": (
      "Metrics are reported only inside each experiment membership and protocol; "
      "the synthesis does not pool frozen utterances with recovered known spans."
    ),
  }


def _markdown(report: dict[str, Any]) -> str:
  lines = [
    "# AcousticXEUS Phase 2 diagnostic synthesis",
    "",
    f"Status: **{report['completion_status']}**",
    "",
    report["comparison_guardrail"],
    "",
    "## Evidence ledger",
    "",
    "| Experiment | Status | Membership | Protocol | Limitations |",
    "|---|---|---|---|---|",
  ]
  for name, item in report["experiments"].items():
    limitations = "; ".join(item["limitations"]) or "See source artifact"
    lines.append(
      f"| {name} | {item['completion_status']} | {item['membership']} | "
      f"{item['evaluation_protocol']} | {limitations} |"
    )
  lines.extend(
    [
      "",
      "## Phase 3 evidence-to-architecture priorities",
      "",
      (
        "Probe accessibility is not evidence that an architecture will improve "
        "recognition. All selection and tuning must use independent development data."
      ),
      "",
    ]
  )
  for item in report["phase3_priorities"]:
    evidence = ", ".join(item["motivating_evidence"]) or "none completed"
    lines.extend(
      [
        f"### {item['modification']} — {item['implementation_priority']}",
        "",
        f"Evidence: {evidence}. {item['evidence_strength']}.",
        "",
        f"Expected benefit: {item['expected_benefit']}",
        "",
        f"Cost: {item['potential_computational_cost']}",
        "",
        f"Controlled experiment: {item['controlled_experiment']}",
        "",
      ]
    )
  return "\n".join(lines).rstrip() + "\n"


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--set", action="append", default=[], dest="variables")
  args = parser.parse_args()
  overrides = {}
  for value in args.variables:
    key, separator, item = value.partition("=")
    if not separator:
      raise ValueError("--set values must use KEY=VALUE")
    overrides[key] = item
  report = synthesize(args.config, overrides)
  output = Path(args.output)
  output.mkdir(parents=True, exist_ok=True)
  atomic_write_json(output / "phase2_report.json", report)
  atomic_write_text(output / "phase2_report.md", _markdown(report))
  print(json.dumps({"status": report["completion_status"]}, indent=2))


if __name__ == "__main__":
  main()
