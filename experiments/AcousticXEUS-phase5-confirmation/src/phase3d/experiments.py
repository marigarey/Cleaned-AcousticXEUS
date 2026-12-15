"""Matched Phase 3D experiment matrix."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

ALL = ("pitch", "formants", "spectral", "energy", "harmonicity", "temporal")


@dataclass(frozen=True)
class Experiment:
  groups: tuple[str, ...] = ()
  boundary_supervision: str = "none"
  articulatory: bool = False
  shuffle: bool = False
  parameter_match: bool = False
  normalization: str = "standard"
  include_unannotated: bool = False
  description: str = ""

  def __post_init__(self):
    if self.boundary_supervision not in {"none", "annotated", "acoustic", "combined"}:
      raise ValueError("Invalid Phase 3D boundary supervision mode")
    if len(set(self.groups)) != len(self.groups) or not set(self.groups) <= set(ALL):
      raise ValueError("Invalid Phase 3D acoustic reconstruction groups")

  @property
  def supervised_boundary(self):
    return self.boundary_supervision in {"annotated", "combined"}

  @property
  def acoustic_boundary(self):
    return self.boundary_supervision in {"acoustic", "combined"}

  def to_dict(self):
    value = asdict(self)
    value["groups"] = list(self.groups)
    return value


MATRIX = {
  "D0": Experiment(description="Matched C0 neural-only baseline"),
  "D1": Experiment(("pitch",), description="Pitch reconstruction"),
  "D2": Experiment(("formants",), description="Formant reconstruction"),
  "D3": Experiment(("spectral",), description="Spectral reconstruction"),
  "D4": Experiment(
    ("energy", "harmonicity", "temporal"),
    description="Energy, harmonicity, and temporal reconstruction",
  ),
  "D5": Experiment(ALL, description="All acoustic reconstruction groups"),
  "D6": Experiment(
    boundary_supervision="annotated", description="Verified boundary supervision"
  ),
  "D7": Experiment(
    boundary_supervision="acoustic", description="Acoustic boundary distillation"
  ),
  "D8": Experiment(
    boundary_supervision="combined", description="Combined boundary supervision"
  ),
  "D9": Experiment(
    ALL,
    boundary_supervision="combined",
    description="Reconstruction and combined boundary supervision",
  ),
  "D10": Experiment(
    ALL,
    boundary_supervision="combined",
    articulatory=True,
    description="Reconstruction, boundaries, and articulatory supervision",
  ),
  "D-shuffled": Experiment(
    ALL, shuffle=True, description="Deterministically shuffled acoustic targets"
  ),
  "D-pm": Experiment(
    parameter_match=True, description="Parameter-matched neural-only control"
  ),
}

# Isolate the three groups previously bundled in D4 and test complementarity.
MATRIX.update({
  "D11": Experiment(("energy",), description="Energy reconstruction"),
  "D12": Experiment(("harmonicity",), description="Harmonicity reconstruction"),
  "D13": Experiment(("temporal",), description="Temporal reconstruction"),
  **{
    f"D-minus-{group}": Experiment(
      tuple(g for g in ALL if g != group), description=f"All groups except {group}"
    )
    for group in ALL
  },
})


# Follow-up arms are opt-in: preserve the historical default matrix.
RESIDUAL_MATRIX = {
  "E0": Experiment(description="Neural-only control"),
  "E1": Experiment(parameter_match=True, description="Residual refinement"),
  "E2": Experiment(boundary_supervision="acoustic", description="Original acoustic boundary teacher"),
  "E3": Experiment(boundary_supervision="acoustic", description="Training-selected refined boundary teacher"),
  "E4": Experiment(boundary_supervision="acoustic", parameter_match=True,
                   description="Residual refinement plus refined acoustic boundaries"),
  "E5": Experiment(boundary_supervision="combined", parameter_match=True,
                   description="Residual refinement plus agreement-gated combined boundaries"),
}


def select(names=None, overrides=None):
  names = list(names or MATRIX)
  overrides = overrides or {}
  available = {**MATRIX, **RESIDUAL_MATRIX}
  if len(names) != len(set(names)) or set(names) - available.keys():
    raise ValueError("Unknown or duplicate Phase 3D experiments")
  result = {}
  for name in names:
    changes = dict(overrides.get(name, {}))
    if "groups" in changes:
      changes["groups"] = tuple(changes["groups"])
    result[name] = replace(available[name], **changes)
  return result
