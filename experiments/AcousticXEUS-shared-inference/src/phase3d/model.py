"""Neural-only inference model with removable training-time acoustic heads."""

from __future__ import annotations

import copy

import torch
from torch import nn

from src.phase3b.model import Phase3BModel


class AcousticPredictionHeads(nn.Module):
  """One prediction head per feature group, sharing the neural adapter state."""

  def __init__(
    self,
    input_dim: int,
    groups: dict[str, list[str] | tuple[str, ...]],
    selected: tuple[str, ...] | list[str],
    *,
    hidden_dim: int | None = None,
    dropout: float = 0.0,
  ):
    super().__init__()
    selected = tuple(selected)
    if input_dim < 1 or hidden_dim is not None and hidden_dim < 1:
      raise ValueError("Acoustic prediction dimensions must be positive")
    if not set(selected) <= groups.keys() or len(set(selected)) != len(selected):
      raise ValueError("Unknown or duplicate acoustic reconstruction group")
    self.groups = selected
    self.features = {name: tuple(groups[name]) for name in selected}
    self.heads = nn.ModuleDict()
    for name in selected:
      output_dim = len(groups[name])
      if output_dim < 1:
        raise ValueError(f"Acoustic group {name!r} has no features")
      self.heads[name] = (
        nn.Linear(input_dim, output_dim)
        if hidden_dim is None
        else nn.Sequential(
          nn.Linear(input_dim, hidden_dim),
          nn.GELU(),
          nn.Dropout(dropout),
          nn.Linear(hidden_dim, output_dim),
        )
      )

  def forward(
    self, hidden: torch.Tensor, mask: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    if hidden.shape[:2] != mask.shape:
      raise ValueError("Hidden states and frame mask have incompatible geometry")
    return {
      name: head(hidden).masked_fill(~mask.unsqueeze(-1), 0)
      for name, head in self.heads.items()
    }


class Phase3DModel(Phase3BModel):
  """Phase 3B recognizer extended only with training-time prediction heads.

  Acoustic measurements are deliberately absent from ``forward``. This makes it
  impossible for IPA, articulatory, or boundary predictions to depend on an
  external acoustic extractor at inference time.
  """

  def __init__(self, *args, acoustic_groups=None, acoustic_selected=(), **kwargs):
    acoustic_hidden_dim = kwargs.pop("acoustic_hidden_dim", None)
    acoustic_dropout = kwargs.pop("acoustic_dropout", 0.0)
    super().__init__(*args, **kwargs)
    self.acoustic_schema = {
      name: tuple(features) for name, features in (acoustic_groups or {}).items()
    }
    self.acoustic_selected = tuple(acoustic_selected)
    self.acoustic_heads = AcousticPredictionHeads(
      self.ipa_head.in_features,
      self.acoustic_schema,
      self.acoustic_selected,
      hidden_dim=acoustic_hidden_dim,
      dropout=acoustic_dropout,
    )
    self.capacity = None

  def configure_acoustic_heads(
    self,
    groups,
    selected,
    *,
    hidden_dim=None,
    dropout=0.0,
  ):
    """Configure heads after the base workflow has constructed the model."""
    self.acoustic_schema = {name: tuple(values) for name, values in groups.items()}
    self.acoustic_selected = tuple(selected)
    self.acoustic_heads = AcousticPredictionHeads(
      self.ipa_head.in_features,
      self.acoustic_schema,
      self.acoustic_selected,
      hidden_dim=hidden_dim,
      dropout=dropout,
    )
    return self

  def match_capacity(self, additional_parameters):
    """Add an IPA-neutral residual MLP close to a requested parameter budget."""
    width = self.ipa_head.in_features
    hidden = max(1, round((int(additional_parameters) - width) / (2 * width + 1)))
    self.capacity = nn.Sequential(
      nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width)
    )
    nn.init.zeros_(self.capacity[-1].weight)
    nn.init.zeros_(self.capacity[-1].bias)
    return self

  def forward(self, representations, mask, *, timestamps=None, pretrained_logits=None):
    hidden = self.encode_neural(representations, mask, timestamps)
    if self.capacity is not None:
      hidden = hidden + self.capacity(hidden)
    output = self.predict(hidden, mask, pretrained_logits)
    output["acoustic_predictions"] = self.acoustic_heads(hidden, mask)
    return output

  def deployment_copy(self) -> Phase3DModel:
    """Return an equivalent model with all reconstruction heads removed."""
    model = copy.deepcopy(self)
    model.acoustic_heads = AcousticPredictionHeads(
      model.ipa_head.in_features, {}, (), hidden_dim=None
    )
    model.acoustic_selected = ()
    return model

  def deployment_state_dict(self) -> dict[str, torch.Tensor]:
    return {
      name: value
      for name, value in self.state_dict().items()
      if not name.startswith("acoustic_heads.")
    }

  def checkpoint_metadata(self):
    return {
      **super().checkpoint_metadata(),
      "phase": "3d",
      "acoustic_schema": {
        name: list(features) for name, features in self.acoustic_schema.items()
      },
      "acoustic_selected": list(self.acoustic_selected),
      "capacity_width": self.capacity[0].out_features
      if self.capacity is not None
      else None,
      "inference_requires_acoustic_extraction": False,
    }
