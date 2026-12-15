"""Explicit lists of primary experiments and matched scientific controls."""

from dataclasses import asdict, dataclass, replace

from .normalization import MODES


@dataclass(frozen=True)
class Experiment:
  groups: tuple
  normalization: str = "standard"
  fusion: str = "concat"
  gate: str = "hard"
  temporal: str = "mlp"
  inputs: str = "values"
  shuffle: bool = False
  augment: bool = False
  parameter_match: bool = False
  identity_init: bool = False


ALL = ("pitch", "formants", "energy", "spectral", "harmonicity", "temporal")
ALL_GROUPS = Experiment(ALL)
GATED = replace(ALL_GROUPS, gate="learned", fusion="residual")
MATRIX = {
  "C0": Experiment((), fusion="none"),
  "C1": Experiment(("pitch",)),
  "C2": Experiment(("formants",)),
  "C3": Experiment(("spectral",)),
  "C4": Experiment(("energy", "harmonicity", "temporal")),
  "C5": ALL_GROUPS,
  "C6": replace(ALL_GROUPS, normalization="robust"),
  "C7": GATED,
  "C8": replace(GATED, temporal="depthwise"),
  "C9": replace(GATED, fusion="film"),
  "C10": replace(GATED, augment=True),
  "C-add": replace(ALL_GROUPS, fusion="add"),
  "C-pm": Experiment((), fusion="none", parameter_match=True),
  "C-acoustic": replace(ALL_GROUPS, fusion="acoustic_only"),
  "C-zero": replace(ALL_GROUPS, inputs="zero"),
  "C-mask": replace(ALL_GROUPS, inputs="mask"),
  "C-reliability": replace(ALL_GROUPS, inputs="reliability"),
  "C-shuffled": replace(ALL_GROUPS, shuffle=True),
  **{f"C-{mode}": replace(ALL_GROUPS, normalization=mode) for mode in MODES},
  **{
    f"C-drop-{group}": replace(
      ALL_GROUPS, groups=tuple(name for name in ALL if name != group)
    )
    for group in ALL
  },
}


def select(names, overrides, *, continuation, augmentation_base="C7"):
  if (
    len(set(names)) != len(names)
    or set(names) - MATRIX.keys()
    or augmentation_base not in MATRIX
    or augmentation_base == "C10"
    or not MATRIX[augmentation_base].groups
  ):
    raise ValueError("Invalid Phase 3C experiment list or augmentation base")
  result = {}
  augmented = replace(MATRIX[augmentation_base], **overrides.get(augmentation_base, {}))
  for name in names:
    spec = MATRIX[name] if name != "C10" else replace(augmented, augment=True)
    spec = replace(spec, **overrides.get(name, {}))
    if continuation:
      spec = replace(spec, identity_init=True)
    result[name] = asdict(spec)
  return result
