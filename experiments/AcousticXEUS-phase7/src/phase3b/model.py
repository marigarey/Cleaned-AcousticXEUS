"""Lightweight fusion, CTC, articulatory, and boundary heads."""

from __future__ import annotations

import math

import torch
from torch import nn

from src.phase3.representation_fusion import RepresentationFusion

from .targets import ArticulatorySchema


class Phase3BModel(nn.Module):
  def __init__(
    self,
    input_dims: dict[str, int],
    projection_dim: int,
    vocabulary_size: int,
    *,
    fusion_method: str = "concat",
    dropout: float = 0.1,
    articulatory_schema: ArticulatorySchema | None = None,
    boundary: bool = False,
    temporal_kernel_size: int | None = None,
    head_strategy: str = "replacement",
    residual_scale: float = 1.0,
  ):
    super().__init__()
    if head_strategy not in {"replacement", "pretrained", "residual"}:
      raise ValueError(f"Unknown prediction head strategy: {head_strategy}")
    if head_strategy == "residual" and (
      not math.isfinite(residual_scale) or residual_scale == 0
    ):
      raise ValueError("Residual scale must be finite and nonzero")
    if head_strategy == "pretrained" and (
      tuple(input_dims) != ("final",) or articulatory_schema or boundary
    ):
      raise ValueError("Pretrained initialization requires direct final-state input")
    self.head_strategy = head_strategy
    self.residual_scale = residual_scale
    if projection_dim not in {128, 256, 512} and projection_dim < 1:
      raise ValueError("Projection dimension must be positive")
    self.input_dims = dict(input_dims)
    self.projection_dim = projection_dim
    self.fusion = (
      None
      if head_strategy == "pretrained"
      else RepresentationFusion(
        input_dims,
        projection_dim,
        method=fusion_method,
        residual_source="final" if "final" in input_dims else next(iter(input_dims)),
        temporal_kernel_size=temporal_kernel_size,
        temporal_dropout=dropout,
      )
    )
    self.dropout = nn.Dropout(dropout)
    self.ipa_head = nn.Linear(
      input_dims["final"] if self.fusion is None else projection_dim, vocabulary_size
    )
    if head_strategy == "residual":
      nn.init.zeros_(self.ipa_head.weight)
      nn.init.zeros_(self.ipa_head.bias)
    self.articulatory_schema = articulatory_schema or ArticulatorySchema({})
    self.articulatory_heads = nn.ModuleDict(
      {
        name: nn.Linear(projection_dim, len(classes))
        for name, classes in self.articulatory_schema.classes.items()
      }
    )
    self.boundary_head = nn.Linear(projection_dim, 1) if boundary else None

  @torch.no_grad()
  def initialize_pretrained_head(self, weight, bias):
    if self.head_strategy != "pretrained" or (
      weight.shape != self.ipa_head.weight.shape
      or bias.shape != self.ipa_head.bias.shape
    ):
      raise ValueError("Pretrained projection is incompatible with the CTC head")
    self.ipa_head.weight.copy_(weight)
    self.ipa_head.bias.copy_(bias)

  def encode_neural(self, representations, mask, timestamps=None):
    selected = {name: representations[name] for name in self.input_dims}
    selected_timestamps = (
      {name: timestamps[name] for name in self.input_dims}
      if timestamps is not None
      else None
    )
    return (
      selected["final"].detach().masked_fill(~mask.unsqueeze(-1), 0)
      if self.fusion is None
      else self.dropout(
        self.fusion(selected, mask, frame_timestamps=selected_timestamps)
      )
    )

  def predict(self, hidden, mask, pretrained_logits=None):
    ipa = self.ipa_head(hidden)
    if self.head_strategy == "residual":
      if pretrained_logits is None or pretrained_logits.shape != ipa.shape:
        raise ValueError("Residual adaptation requires frame-aligned pretrained logits")
      if not torch.isfinite(pretrained_logits[mask]).all():
        raise ValueError("Pretrained logits must be finite on valid frames")
      ipa = pretrained_logits.detach() + self.residual_scale * ipa
    ipa = ipa.masked_fill(~mask.unsqueeze(-1), 0)
    articulatory = {
      name: head(hidden).masked_fill(~mask.unsqueeze(-1), 0)
      for name, head in self.articulatory_heads.items()
    }
    boundary = (
      self.boundary_head(hidden).squeeze(-1).masked_fill(~mask, 0)
      if self.boundary_head is not None
      else None
    )
    return {
      "hidden": hidden,
      "ipa_logits": ipa,
      "articulatory_logits": articulatory,
      "boundary_logits": boundary,
    }

  def forward(self, representations, mask, *, timestamps=None, pretrained_logits=None):
    hidden = self.encode_neural(representations, mask, timestamps)
    return self.predict(hidden, mask, pretrained_logits)

  @property
  def trainable_parameters(self):
    return sum(value.numel() for value in self.parameters() if value.requires_grad)

  def checkpoint_metadata(self) -> dict:
    return {
      "input_dims": self.input_dims,
      "projection_dim": self.projection_dim,
      "articulatory_schema": self.articulatory_schema.to_dict(),
      "boundary": self.boundary_head is not None,
      "trainable_parameters": self.trainable_parameters,
      "head_strategy": self.head_strategy,
      "residual_scale": self.residual_scale,
    }
