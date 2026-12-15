"""Controlled Phase 3B experiment definitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class ExperimentSpec:
  experiment_id: str
  representations: tuple[str, ...]
  articulatory: bool = False
  boundary: bool = False
  trainable: bool = True
  fusion_method: str = "concat"
  projection_dim: int | None = None
  parameter_match_to: str | None = None
  description: str = ""
  head_strategy: str = "replacement"
  posterior_regularization: bool = False
  known_span_training: bool = False
  residual_base: str = "final"

  def to_dict(self) -> dict:
    value = asdict(self)
    value["representations"] = list(self.representations)
    return value


EXPERIMENTS = {
  "B0": ExperimentSpec(
    "B0", (), trainable=False, description="Unmodified PhoneticXEUS baseline"
  ),
  "B1": ExperimentSpec("B1", ("final",), description="Final layer + CTC"),
  "B2": ExperimentSpec("B2", ("12",), description="Layer 12 + CTC"),
  "B3": ExperimentSpec("B3", ("12", "final"), description="Layer 12/final + CTC"),
  "B4": ExperimentSpec("B4", ("frontend", "final"), description="Frontend/final + CTC"),
  "B5": ExperimentSpec(
    "B5", ("frontend", "12", "final"), description="Three-way + CTC"
  ),
  "B6": ExperimentSpec(
    "B6",
    ("frontend", "12", "final"),
    articulatory=True,
    description="Three-way + CTC + articulatory",
  ),
  "B7": ExperimentSpec(
    "B7",
    ("frontend", "12", "final"),
    articulatory=True,
    boundary=True,
    description="Three-way + CTC + articulatory + boundary",
  ),
}

REFERENCE_CONTROLS = (
  "original_final_greedy",
  "original_layer12_greedy",
  "phase3a_static_pair",
  "phase3a_calibrated_pair",
  "phase3a_selected_decoder",
)

OPTIONAL_EXPERIMENTS = {
  "B1-P": ExperimentSpec("B1-P", ("final",), head_strategy="pretrained"),
  "B1-R": ExperimentSpec("B1-R", ("final",), head_strategy="residual"),
  "B3-R": ExperimentSpec("B3-R", ("12", "final"), head_strategy="residual"),
  "B3-R-A7": ExperimentSpec(
    "B3-R-A7", ("12", "final"), head_strategy="residual", residual_base="A7"
  ),
  "B3-R-SPAN": ExperimentSpec(
    "B3-R-SPAN", ("12", "final"), head_strategy="residual", known_span_training=True
  ),
  "B3-R-A7-SPAN": ExperimentSpec(
    "B3-R-A7-SPAN",
    ("12", "final"),
    head_strategy="residual",
    residual_base="A7",
    known_span_training=True,
  ),
  "B1-PM": ExperimentSpec(
    "B1-PM",
    ("final",),
    parameter_match_to="B5",
    description="Optional final-only control matched as closely as possible to B5",
  ),
  "B5-SCALAR": ExperimentSpec(
    "B5-SCALAR",
    ("frontend", "12", "final"),
    fusion_method="scalar",
    description="Secondary trainable static-weight ablation",
  ),
  "B5-GATED": ExperimentSpec(
    "B5-GATED",
    ("frontend", "12", "final"),
    fusion_method="gated",
    description="Secondary frame-dependent gating ablation",
  ),
  "B8-ALL": ExperimentSpec(
    "B8-ALL",
    ("frontend", "4", "8", "12", "final"),
    description="Optional all-layer extension, not a primary experiment",
  ),
}


def select_experiments(
  names: list[str] | None, ablations=None
) -> dict[str, ExperimentSpec]:
  selected = names or list(EXPERIMENTS)
  available = {**EXPERIMENTS, **OPTIONAL_EXPERIMENTS}
  for suffix, flag in (
    ("KL", "posterior_regularization"),
    ("SPAN", "known_span_training"),
  ):
    if not any(
      name.endswith(f"-{suffix}") for name in selected if name not in available
    ):
      continue
    architecture = (ablations or {}).get(flag, "B3-R")
    if architecture not in available or not available[architecture].trainable:
      raise ValueError(f"Invalid ablation architecture: {architecture}")
    name = f"{architecture}-{suffix}"
    available[name] = replace(
      available[architecture], experiment_id=name, **{flag: True}
    )
  unknown = sorted(set(selected) - available.keys())
  if unknown or len(selected) != len(set(selected)):
    raise ValueError(f"Unknown or duplicate Phase 3B experiments: {unknown}")
  return {name: available[name] for name in selected}
