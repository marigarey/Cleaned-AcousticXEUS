"""Reference-independent rule-based and trainable CTC head gating."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .uncertainty import head_disagreement, posterior_features

FEATURE_NAMES = (
  "duration_sec",
  "valid_frames",
  "entropy",
  "normalized_entropy",
  "blank_probability",
  "nonblank_mass",
  "top2_margin",
  "maximum_nonblank",
  "head_agreement",
  "jensen_shannon",
  "temporal_instability",
)
HEAD_FEATURES = (
  "entropy",
  "normalized_entropy",
  "blank_probability",
  "nonblank_mass",
  "top2_margin",
  "maximum_nonblank",
  "temporal_instability",
)


def feature_names(heads):
  return FEATURE_NAMES + tuple(
    f"{head}.{name}" for head in heads for name in HEAD_FEATURES
  )


def gating_features(
  logits, blank_id, duration_sec, selected_features=None
) -> np.ndarray:
  """Build [frame, feature] inputs using only inference-available signals."""
  if duration_sec <= 0 or not logits:
    raise ValueError("Gating requires positive duration and CTC heads")
  frames = next(iter(logits.values())).shape[0]
  per_head = [posterior_features(value, blank_id) for value in logits.values()]
  disagreement = head_disagreement(logits)
  columns = [
    np.full(frames, np.log1p(duration_sec)),
    np.full(frames, np.log1p(frames)),
    np.mean([item["entropy"] for item in per_head], axis=0),
    np.mean([item["normalized_entropy"] for item in per_head], axis=0),
    np.mean([item["blank_probability"] for item in per_head], axis=0),
    np.mean([item["nonblank_mass"] for item in per_head], axis=0),
    np.mean([item["top2_margin"] for item in per_head], axis=0),
    np.mean([item["maximum_nonblank"] for item in per_head], axis=0),
    disagreement["argmax_agreement"],
    disagreement["jensen_shannon"],
    np.mean([item["temporal_instability"] for item in per_head], axis=0),
  ]
  columns.extend(item[name] for item in per_head for name in HEAD_FEATURES)
  names = feature_names(logits)
  if selected_features is not None:
    if not selected_features or set(selected_features) - set(names):
      raise ValueError("Invalid gate feature selection")
    columns = [columns[names.index(name)] for name in selected_features]
  return np.stack(columns, axis=-1).astype(np.float32)


def smooth_weights(weights: np.ndarray, radius: int) -> np.ndarray:
  values = np.asarray(weights, dtype=np.float64)
  if values.ndim != 2 or radius < 0:
    raise ValueError("Expected [frame, head] weights and nonnegative radius")
  if radius == 0 or len(values) == 0:
    return values / values.sum(axis=-1, keepdims=True)
  padded = np.pad(values, ((radius, radius), (0, 0)), mode="edge")
  cumulative = np.vstack([np.zeros((1, values.shape[1])), np.cumsum(padded, axis=0)])
  width = 2 * radius + 1
  result = (cumulative[width:] - cumulative[:-width]) / width
  return result / result.sum(axis=-1, keepdims=True)


@dataclass(frozen=True)
class RuleGate:
  final_head: str = "final"
  alternate_head: str = "12"
  blank_threshold: float = 0.65
  entropy_threshold: float = 0.65
  alternate_weight: float = 0.65
  utterance_level: bool = False
  smoothing_radius: int = 0
  signal_thresholds: dict[str, float] | None = None

  def weights(
    self, logits: dict[str, np.ndarray], blank_id: int, duration_sec: float
  ) -> tuple[tuple[str, ...], np.ndarray]:
    heads = (self.alternate_head, self.final_head)
    if heads[0] == heads[1] or any(name not in logits for name in heads):
      raise ValueError("Rule gate heads are unavailable")
    if not 0 <= self.alternate_weight <= 1:
      raise ValueError("Rule gate alternate weight must lie in [0, 1]")
    thresholds = (
      self.signal_thresholds
      if self.signal_thresholds is not None
      else {
        f"{self.final_head}.blank_probability": self.blank_threshold,
        f"{self.final_head}.normalized_entropy": self.entropy_threshold,
      }
    )
    features = gating_features(
      {name: logits[name] for name in heads}, blank_id, duration_sec, list(thresholds)
    )
    use_alternate = (features >= np.array(list(thresholds.values()))).any(axis=-1)
    if self.utterance_level and len(use_alternate):
      use_alternate[:] = use_alternate.mean() >= 0.5
    alt = np.where(use_alternate, self.alternate_weight, 1 - self.alternate_weight)
    result = np.stack([alt, 1 - alt], axis=-1)
    return heads, smooth_weights(result, self.smoothing_radius)


class GatingNetwork(nn.Module):
  """Small gate independent of the frozen backbone."""

  def __init__(
    self,
    heads: tuple[str, ...],
    *,
    input_dim: int | None = None,
    hidden_dim: int = 16,
    utterance_level: bool = False,
  ):
    super().__init__()
    input_dim = len(feature_names(heads)) if input_dim is None else input_dim
    if len(set(heads)) < 2 or input_dim < 1 or hidden_dim < 1:
      raise ValueError("Gating network dimensions and head count must be positive")
    self.heads = heads
    self.utterance_level = utterance_level
    self.network = nn.Sequential(
      nn.Linear(input_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, len(heads))
    )

  def forward(
    self, features: torch.Tensor, mask: torch.Tensor | None = None
  ) -> torch.Tensor:
    if features.ndim != 3:
      raise ValueError("Gate features must have shape [batch, frame, feature]")
    if self.utterance_level:
      if mask is None:
        pooled = features.mean(dim=1)
      else:
        valid = mask.to(features.dtype).unsqueeze(-1)
        pooled = (features * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
      scores = self.network(pooled).unsqueeze(1).expand(-1, features.shape[1], -1)
    else:
      scores = self.network(features)
    return torch.softmax(scores, dim=-1)


def ctc_gating_loss(
  head_logits: dict[str, torch.Tensor],
  weights: torch.Tensor,
  targets: torch.Tensor,
  input_lengths: torch.Tensor,
  target_lengths: torch.Tensor,
  blank_id: int,
  heads: tuple[str, ...],
) -> torch.Tensor:
  """Frozen-head arithmetic posterior fusion optimized with valid CTC targets."""
  stacked = torch.stack(
    [head_logits[name].detach().log_softmax(dim=-1) for name in heads], dim=-2
  )
  log_posterior = torch.logsumexp(
    stacked + weights.clamp_min(torch.finfo(weights.dtype).tiny).log().unsqueeze(-1),
    dim=-2,
  )
  return nn.functional.ctc_loss(
    log_posterior.transpose(0, 1),
    targets,
    input_lengths,
    target_lengths,
    blank=blank_id,
    zero_infinity=False,
  )
