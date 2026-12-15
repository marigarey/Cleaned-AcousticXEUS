"""Fail-closed fixed and adaptive early-exit policy configuration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class EarlyExitDecision:
  layer: int | None
  reason: str
  confidence: float | None = None
  fallback_to_full: bool = False


@dataclass(frozen=True)
class EarlyExitPolicy:
  mode: str = "full"
  fixed_layer: int | None = None
  architecture_layers: dict[str, int] | None = None
  threshold: float | None = None
  calibration_fingerprint: str | None = None
  adaptive_enabled: bool = False

  @classmethod
  def from_config(cls, config: dict) -> EarlyExitPolicy:
    policy = cls(
      mode=config.get("mode", "full"),
      fixed_layer=config.get("fixed_layer"),
      architecture_layers=config.get("architecture_layers"),
      threshold=config.get("threshold"),
      calibration_fingerprint=config.get("calibration_fingerprint"),
      adaptive_enabled=bool(config.get("adaptive_enabled", False)),
    )
    policy.validate()
    return policy

  def validate(self) -> None:
    if self.mode not in {"full", "fixed", "architecture", "confidence"}:
      raise ValueError(f"Unknown early-exit mode {self.mode!r}")
    if self.mode == "fixed" and not self.fixed_layer:
      raise ValueError("Fixed early exit requires fixed_layer")
    if self.mode == "architecture" and not self.architecture_layers:
      raise ValueError("Architecture early exit requires architecture_layers")
    if self.mode == "confidence":
      if not self.adaptive_enabled:
        raise ValueError("Confidence-dependent early exit is disabled by default")
      if self.threshold is None or not 0 <= self.threshold <= 1:
        raise ValueError("Confidence early exit requires a threshold in [0, 1]")
      if not self.calibration_fingerprint:
        raise ValueError("Confidence early exit requires development calibration")

  def decide(
    self,
    *,
    architecture: str,
    layer: int | None = None,
    logits: np.ndarray | None = None,
  ) -> EarlyExitDecision:
    if self.mode == "full":
      return EarlyExitDecision(None, "full_backbone_policy")
    if self.mode == "fixed":
      return EarlyExitDecision(self.fixed_layer, "fixed_intermediate_layer")
    if self.mode == "architecture":
      selected = (self.architecture_layers or {}).get(architecture)
      return EarlyExitDecision(
        selected,
        "architecture_mapping" if selected else "unmapped_architecture",
        fallback_to_full=selected is None,
      )
    if logits is None or layer is None or not logits.size:
      return EarlyExitDecision(
        None, "missing_confidence_evidence", fallback_to_full=True
      )
    probabilities = _softmax(np.asarray(logits, dtype=np.float64))
    confidence = float(probabilities.max(axis=-1).mean())
    if confidence >= float(self.threshold):
      return EarlyExitDecision(layer, "calibrated_confidence_threshold", confidence)
    return EarlyExitDecision(
      None, "confidence_below_threshold", confidence, fallback_to_full=True
    )


def _softmax(values: np.ndarray) -> np.ndarray:
  shifted = values - values.max(axis=-1, keepdims=True)
  exponent = np.exp(shifted)
  return exponent / exponent.sum(axis=-1, keepdims=True)


def load_calibration(path: str | Path, expected_fingerprint: str) -> dict:
  """Load a development-only calibration artifact and verify exact bytes."""
  source = Path(path)
  actual = hashlib.sha256(source.read_bytes()).hexdigest()
  if actual != expected_fingerprint:
    raise ValueError("Early-exit calibration fingerprint mismatch")
  payload = json.loads(source.read_text())
  if payload.get("cohort_role") != "development" or payload.get(
    "uses_references_at_inference"
  ):
    raise ValueError(
      "Early-exit calibration must be development-only and reference-free at inference"
    )
  return payload
