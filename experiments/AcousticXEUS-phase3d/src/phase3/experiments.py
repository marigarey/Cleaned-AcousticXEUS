"""Named, comparable Phase 3A decoder experiment configurations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.special import softmax

from .adaptive import RuleGate
from .calibration import Calibration, calibrate_heads
from .decoding import Decoded, greedy_decode, prefix_beam_decode
from .fusion import fuse_dynamic, fuse_logits, normalize_weights
from .uncertainty import head_disagreement, posterior_features


@dataclass(frozen=True)
class Experiment:
  experiment_id: str
  heads: tuple[str, ...] = ("final",)
  fusion: str = "probability"
  weights: dict[str, float] = field(default_factory=lambda: {"final": 1.0})
  calibration: Calibration = Calibration()
  head_calibration: dict[str, Calibration] = field(default_factory=dict)
  decoder: str = "greedy"
  beam_width: int = 10
  token_prune: int | None = None
  adaptive: str | None = None
  adaptive_options: dict[str, Any] = field(default_factory=dict)

  @property
  def decode_heads(self) -> tuple[str, ...]:
    if self.adaptive == "rule":
      gate = RuleGate(**self.adaptive_options)
      return (gate.alternate_head, gate.final_head)
    return self.heads

  @classmethod
  def from_dict(cls, value: dict[str, Any]) -> Experiment:
    return cls(
      **{
        **value,
        "heads": tuple(value.get("heads", ("final",))),
        "calibration": Calibration(**value.get("calibration", {})),
        "head_calibration": {
          name: Calibration(**settings)
          for name, settings in value.get("head_calibration", {}).items()
        },
      }
    )


def named_experiments() -> dict[str, Experiment]:
  uniform = {name: 0.25 for name in ("4", "8", "12", "final")}
  return {
    "A0": Experiment("A0"),
    "A1": Experiment("A1", decoder="beam"),
    "A2": Experiment("A2", calibration=Calibration(temperature=1.25)),
    "A3": Experiment("A3", calibration=Calibration(blank_bias=-0.5)),
    "A4-4": Experiment("A4-4", heads=("4",), weights={"4": 1}),
    "A4-8": Experiment("A4-8", heads=("8",), weights={"8": 1}),
    "A4-12": Experiment("A4-12", heads=("12",), weights={"12": 1}),
    "A5": Experiment("A5", heads=("12", "final"), weights={"12": 0.5, "final": 0.5}),
    "A6": Experiment("A6", heads=("4", "8", "12", "final"), weights=uniform),
    "A7": Experiment(
      "A7",
      heads=("12", "final"),
      weights={"12": 0.5, "final": 0.5},
      calibration=Calibration(blank_bias=-0.5),
    ),
    "A8": Experiment(
      "A8",
      heads=("12", "final"),
      weights={"12": 0.5, "final": 0.5},
      adaptive="rule",
    ),
    "A9": Experiment(
      "A9",
      heads=("4", "8", "12", "final"),
      weights=uniform,
      adaptive="trainable",
    ),
    "A10": Experiment(
      "A10",
      heads=("12", "final"),
      weights={"12": 0.5, "final": 0.5},
      decoder="beam",
    ),
  }


def decode_experiment(
  logits: dict[str, np.ndarray],
  vocabulary: tuple[str, ...],
  blank_id: int,
  experiment: Experiment,
  *,
  valid_mask: np.ndarray | None = None,
  duration_sec: float,
  trainable_weights: np.ndarray | None = None,
  include_frame_outputs: bool = False,
) -> tuple[Decoded, dict[str, Any]]:
  gate = (
    RuleGate(**experiment.adaptive_options) if experiment.adaptive == "rule" else None
  )
  heads = experiment.decode_heads
  logits = {name: logits[name] for name in heads}
  if valid_mask is not None:
    if valid_mask.dtype != np.bool_ or valid_mask.shape != (
      len(next(iter(logits.values()))),
    ):
      raise ValueError("Experiment mask must be boolean and frame-aligned")
    logits = {name: values[valid_mask] for name, values in logits.items()}
    if trainable_weights is not None and len(trainable_weights) == len(valid_mask):
      trainable_weights = trainable_weights[valid_mask]
  calibrated = calibrate_heads(
    logits,
    blank_id,
    global_calibration=experiment.calibration,
    per_head=experiment.head_calibration,
  )
  dynamic_weights = None
  if gate is not None:
    _, dynamic_weights = gate.weights(calibrated, blank_id, duration_sec)
    combined = fuse_dynamic(calibrated, heads=heads, frame_weights=dynamic_weights)
    weight_summary: Any = {
      name: float(dynamic_weights[:, index].mean()) if len(dynamic_weights) else None
      for index, name in enumerate(heads)
    }
  elif experiment.adaptive == "trainable":
    if trainable_weights is None:
      raise ValueError("A9 requires reference-independent weights from a trained gate")
    dynamic_weights = trainable_weights
    combined = fuse_dynamic(
      calibrated, heads=experiment.heads, frame_weights=trainable_weights
    )
    weight_summary = {
      name: float(trainable_weights[:, index].mean())
      if len(trainable_weights)
      else None
      for index, name in enumerate(experiment.heads)
    }
  elif experiment.adaptive is not None:
    raise ValueError(f"Unknown adaptive strategy {experiment.adaptive!r}")
  elif len(experiment.heads) == 1:
    combined = calibrated[experiment.heads[0]]
    weight_summary = {experiment.heads[0]: 1.0}
  else:
    combined = fuse_logits(
      calibrated,
      heads=experiment.heads,
      weights=experiment.weights,
      method=experiment.fusion,
    )
    weight_summary = dict(
      zip(heads, normalize_weights(experiment.weights, heads).tolist(), strict=True)
    )
  if experiment.decoder == "greedy":
    decoded = greedy_decode(combined, vocabulary, blank_id)
  elif experiment.decoder == "beam":
    decoded = prefix_beam_decode(
      combined,
      vocabulary,
      blank_id,
      beam_width=experiment.beam_width,
      token_prune=experiment.token_prune,
    )
  else:
    raise ValueError(f"Unknown decoder {experiment.decoder!r}")
  confidence = None
  if decoded.frame_token_ids is not None:
    ids = np.asarray(decoded.frame_token_ids, dtype=int)
    edges = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    posterior = softmax(combined, axis=-1)
    confidence = [
      float(posterior[a:b, ids[a]].max())
      for a, b in zip(edges[:-1], edges[1:], strict=True)
      if a < b and ids[a] != blank_id
    ]
  info = {
    "mean_fusion_weights": weight_summary,
    "phone_confidence_proxy": confidence,
  }
  if include_frame_outputs:
    info["frame_uncertainty"] = {
      **posterior_features(combined, blank_id),
      **head_disagreement(calibrated),
    }
    info["frame_weights"] = (
      dynamic_weights
      if dynamic_weights is not None
      else np.broadcast_to(
        [weight_summary[name] for name in heads], (len(combined), len(heads))
      )
    )
    info["heads"] = heads
  return decoded, info
