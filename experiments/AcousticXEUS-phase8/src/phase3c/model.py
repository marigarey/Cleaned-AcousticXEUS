"""Low-dimensional acoustic encoding and Phase 3B-compatible conditioning."""

from time import perf_counter

import torch
from torch import nn

from src.phase3b.model import Phase3BModel


def _sync(mask):
  if mask.device.type == "cuda":
    torch.cuda.synchronize(mask.device)


class AcousticEncoder(nn.Module):
  def __init__(
    self,
    groups,
    selected,
    *,
    width=32,
    dropout=0.1,
    gate="hard",
    temporal="mlp",
    activation="gelu",
    layer_norm=True,
    inputs="values",
  ):
    super().__init__()
    if (
      width < 1
      or gate not in {"hard", "continuous", "learned"}
      or temporal not in {"mlp", "cnn", "depthwise", "gru"}
      or activation not in {"gelu", "relu", "silu"}
      or inputs not in {"values", "mask", "reliability", "zero"}
      or not selected
      or len(set(selected)) != len(selected)
    ):
      raise ValueError("Invalid acoustic encoder configuration")
    self.mode = gate
    self.inputs = inputs
    self.temporal = temporal
    self.groups = tuple(selected)
    self.indices = {}
    self.blocks = nn.ModuleDict()
    self.gates = nn.ModuleDict()
    offset = 0
    activity = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[activation]
    for name, features in groups.items():
      size = len(features)
      if name in self.groups:
        self.indices[name] = slice(offset, offset + size)
        self.blocks[name] = nn.Sequential(
          nn.Linear(size * (3 if inputs == "values" else 1), width),
          nn.LayerNorm(width) if layer_norm else nn.Identity(),
          activity(),
          nn.Dropout(dropout),
        )
        if gate == "learned":
          self.gates[name] = nn.Linear(2, 1)
      offset += size
    if set(self.groups) != self.indices.keys():
      raise ValueError("Unknown acoustic feature group")
    self.output_dim = width * len(self.groups)
    depth = self.output_dim
    if temporal == "gru":
      self.context = nn.GRU(depth, depth, batch_first=True)
    elif temporal in {"cnn", "depthwise"}:
      self.context = nn.Sequential(
        nn.Conv1d(
          depth, depth, 3, padding=1, groups=depth if temporal == "depthwise" else 1
        ),
        activity(),
        nn.Conv1d(depth, depth, 1),
      )

  def forward(self, acoustic, mask):
    values, valid, reliability = acoustic
    if (
      values.ndim != 3
      or values.shape != valid.shape
      or values.shape != reliability.shape
      or values.shape[:2] != mask.shape
    ):
      raise ValueError("Acoustic values, validity, and reliability must share [B,T,F]")
    valid = valid & mask[..., None] & torch.isfinite(values)
    reliability = torch.nan_to_num(reliability).clamp(0, 1).masked_fill(~valid, 0)
    safe = values.masked_fill(~valid, 0)
    encoded, gates, evidence, available = [], [], [], []
    for name in self.groups:
      sl = self.indices[name]
      valid_group = valid[..., sl]
      evidence_group = reliability[..., sl]
      count = valid_group.sum(-1, keepdim=True)
      density = valid_group.float().mean(-1, keepdim=True)
      confidence = evidence_group.sum(-1, keepdim=True) / count.clamp_min(1)
      present = (count > 0) & (self.inputs != "zero")
      if self.inputs == "mask":
        data = valid_group.float()
        confidence = density
      elif self.inputs == "reliability":
        data = evidence_group
      elif self.inputs == "zero":
        data = torch.zeros_like(safe[..., sl])
      else:
        data = torch.cat((safe[..., sl], valid_group.float(), evidence_group), -1)
      gate = present.float()
      if self.mode == "continuous":
        gate = gate * confidence
      elif self.mode == "learned":
        gate = gate * torch.sigmoid(
          self.gates[name](torch.cat((density, confidence), -1))
        )
      encoded.append(self.blocks[name](data) * gate)
      gates.append(gate)
      evidence.extend((density, confidence))
      available.append(present)
    output = torch.cat(encoded, dim=-1)
    present = torch.cat(available, dim=-1).any(-1, keepdim=True)
    if self.temporal == "gru" and output.shape[1]:
      # A causal encoder sees previous valid frames and never sees right padding.
      output = output + self.context(output)[0]
    elif self.temporal in {"cnn", "depthwise"} and output.shape[1]:
      output = output + self.context(output.transpose(1, 2)).transpose(1, 2)
    return (
      output.masked_fill(~present, 0),
      present,
      torch.cat(evidence, -1),
      dict(zip(self.groups, gates, strict=True)),
    )


class ConditionedModel(Phase3BModel):
  """The unmodified Phase 3B prediction heads receive the conditioned state."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.neural_constructor = {
      key: kwargs[key]
      for key in ("fusion_method", "dropout", "temporal_kernel_size")
      if key in kwargs
    }

  def add_acoustics(self, schema, spec, settings):
    self.acoustic_spec = spec
    self.acoustic_schema = schema
    self.acoustic_settings = dict(settings)
    self.timed = False
    self.fusion_mode = spec["fusion"]
    self.acoustic_encoder = None
    self.capacity = None
    if self.fusion_mode not in {
      "concat",
      "add",
      "residual",
      "film",
      "acoustic_only",
      "none",
    }:
      raise ValueError(f"Unknown acoustic fusion mode {self.fusion_mode}")
    groups = spec["groups"]
    if not groups:
      return
    self.acoustic_encoder = AcousticEncoder(
      schema,
      groups,
      width=settings.get("width", 32),
      dropout=settings.get("dropout", 0.1),
      gate=spec["gate"],
      temporal=spec["temporal"],
      activation=settings.get("activation", "gelu"),
      layer_norm=settings.get("layer_norm", True),
      inputs=spec["inputs"],
    )
    depth = self.acoustic_encoder.output_dim
    neural = self.ipa_head.in_features
    joined = neural + depth if self.fusion_mode == "concat" else depth
    width = neural * (2 if self.fusion_mode == "film" else 1)
    self.acoustic_projection = nn.Linear(joined, width)
    if self.fusion_mode == "residual":
      self.acoustic_gate = nn.Linear(
        neural + depth + 2 * len(groups), neural if settings.get("vector_gate") else 1
      )
    preserve = (
      spec.get("identity_init")
      or self.head_strategy == "pretrained"
      or self.fusion_mode in {"residual", "film"}
    )
    if preserve and self.fusion_mode != "acoustic_only":
      nn.init.zeros_(self.acoustic_projection.weight)
      nn.init.zeros_(self.acoustic_projection.bias)
      if self.fusion_mode == "concat":
        with torch.no_grad():
          self.acoustic_projection.weight[:, :neural].copy_(torch.eye(neural))
    if self.fusion_mode == "acoustic_only":
      if self.fusion is not None:
        self.fusion.requires_grad_(False)
      if self.head_strategy == "residual":
        raise ValueError(
          "Acoustic-only control requires a replacement or copied direct head"
        )

  def match_capacity(self, additional):
    width = self.ipa_head.in_features
    hidden = max(1, round((additional - width) / (2 * width + 1)))
    self.capacity = nn.Sequential(
      nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width)
    )
    nn.init.zeros_(self.capacity[-1].weight)
    nn.init.zeros_(self.capacity[-1].bias)

  def forward(
    self,
    representations,
    mask,
    *,
    timestamps=None,
    pretrained_logits=None,
    acoustic=None,
  ):
    if self.fusion_mode == "acoustic_only":
      hidden = self.ipa_head.weight.new_zeros((*mask.shape, self.ipa_head.in_features))
    else:
      hidden = self.encode_neural(representations, mask, timestamps)
    if self.capacity is not None:
      hidden = hidden + self.capacity(hidden)
    diagnostics = {}
    if self.acoustic_encoder is not None:
      if acoustic is None:
        raise ValueError("Conditioned model requires aligned acoustic evidence")
      if self.timed:
        _sync(mask)
        start = perf_counter()
      encoded, present, evidence, gates = self.acoustic_encoder(acoustic, mask)
      if self.timed:
        _sync(mask)
        diagnostics["encoder_seconds"] = perf_counter() - start
        start = perf_counter()
      if self.fusion_mode == "concat":
        candidate = self.acoustic_projection(torch.cat((hidden, encoded), -1))
      else:
        correction = self.acoustic_projection(encoded)
        if self.fusion_mode == "film":
          scale, bias = correction.chunk(2, -1)
          candidate = (1 + scale) * hidden + bias
        elif self.fusion_mode == "acoustic_only":
          candidate = correction
        else:
          if self.fusion_mode == "residual":
            gate = torch.sigmoid(
              self.acoustic_gate(torch.cat((hidden, encoded, evidence), -1))
            )
            diagnostics["fusion_gate"] = gate.masked_fill(~present, 0)
            correction = correction * gate
          candidate = hidden + correction
      hidden = torch.where(present, candidate, hidden)
      diagnostics["acoustic_gates"] = gates
      if self.timed:
        _sync(mask)
        diagnostics["fusion_seconds"] = perf_counter() - start
    return {
      **self.predict(hidden.masked_fill(~mask[..., None], 0), mask, pretrained_logits),
      **diagnostics,
    }

  def checkpoint_metadata(self):
    return {
      **super().checkpoint_metadata(),
      "acoustic_spec": self.acoustic_spec,
      "acoustic_schema": self.acoustic_schema,
      "acoustic_settings": self.acoustic_settings,
      "neural_constructor": self.neural_constructor,
      "capacity_width": self.capacity[0].out_features
      if self.capacity is not None
      else None,
    }
