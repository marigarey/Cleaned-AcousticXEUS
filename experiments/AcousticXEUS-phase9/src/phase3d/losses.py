"""Reliability-aware acoustic reconstruction and Phase 3D multitask loss."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _connected_zero(values) -> torch.Tensor:
  tensors = []
  if isinstance(values, dict):
    tensors = list(values.values())
  elif torch.is_tensor(values):
    tensors = [values]
  if not tensors:
    return torch.zeros(())
  return sum((value.sum() * 0 for value in tensors), tensors[0].new_zeros(()))


class AcousticReconstructionLoss(nn.Module):
  """Feature-normalized, group-normalized reliability-weighted Huber loss."""

  def __init__(self, groups, *, delta=1.0, group_weights=None, absolute_reliability=False):
    super().__init__()
    self.absolute_reliability = absolute_reliability
    if not math.isfinite(delta) or delta <= 0:
      raise ValueError("Huber delta must be finite and positive")
    self.groups = {name: tuple(features) for name, features in groups.items()}
    self.delta = float(delta)
    self.group_weights = dict(group_weights or {})
    if any(
      name not in self.groups or not math.isfinite(weight) or weight < 0
      for name, weight in self.group_weights.items()
    ):
      raise ValueError("Invalid acoustic feature-group weight")

  @staticmethod
  def _group_input(value, group, groups):
    if isinstance(value, dict):
      return value.get(group)
    offset = 0
    for name, features in groups.items():
      width = len(features)
      if name == group:
        return value[..., offset : offset + width]
      offset += width
    return None

  def forward(
    self,
    predictions,
    targets,
    valid,
    reliability,
    *,
    frame_mask=None,
  ):
    zero = _connected_zero(predictions)
    group_losses = {}
    feature_losses = {}
    feature_counts = {}
    feature_support = {}
    weighted_groups = []
    weights = []
    total_count = 0
    total_support = zero.detach().new_zeros(())
    for group, prediction in predictions.items():
      if group not in self.groups:
        raise ValueError(f"Prediction uses unknown acoustic group {group!r}")
      target = self._group_input(targets, group, self.groups)
      available = self._group_input(valid, group, self.groups)
      confidence = self._group_input(reliability, group, self.groups)
      if target is None or available is None or confidence is None:
        continue
      if (
        prediction.shape != target.shape
        or target.shape != available.shape
        or (confidence.shape != target.shape)
      ):
        raise ValueError(f"Acoustic target geometry differs for group {group!r}")
      keep = available.bool() & torch.isfinite(target) & torch.isfinite(prediction)
      if frame_mask is not None:
        if frame_mask.shape != target.shape[:2]:
          raise ValueError("Acoustic frame mask has incompatible geometry")
        keep &= frame_mask.unsqueeze(-1)
      safe_target = torch.where(keep, target, torch.zeros_like(target))
      safe_prediction = torch.where(keep, prediction, torch.zeros_like(prediction))
      confidence = torch.nan_to_num(confidence, nan=0.0, posinf=0.0, neginf=0.0)
      confidence = confidence.clamp(0, 1).masked_fill(~keep, 0)
      per_value = F.huber_loss(
        safe_prediction, safe_target, delta=self.delta, reduction="none"
      )
      per_feature_support = confidence.sum(dim=tuple(range(confidence.ndim - 1)))
      per_feature_sum = (per_value * confidence).sum(
        dim=tuple(range(confidence.ndim - 1))
      )
      from .reliability import feature_average

      counts = keep.sum(dim=tuple(range(confidence.ndim - 1)))
      per_feature, supported = feature_average(
        per_feature_sum, per_feature_support, counts, self.absolute_reliability
      )
      group_loss = (
        per_feature[supported].mean() if supported.any() else prediction.sum() * 0
      )
      group_losses[group] = group_loss
      names = self.groups[group]
      for index, name in enumerate(names):
        key = f"{group}/{name}"
        feature_losses[key] = per_feature[index].detach() if supported[index] else None
        feature_counts[key] = int(keep[..., index].sum())
        feature_support[key] = float(per_feature_support[index].detach())
      count = int(keep.sum())
      support = per_feature_support.sum()
      total_count += count
      total_support = total_support + support.detach()
      if supported.any() and self.group_weights.get(group, 1.0) > 0:
        weight = self.group_weights.get(group, 1.0)
        weighted_groups.append(group_loss * weight)
        weights.append(weight)
    loss = sum(weighted_groups, zero) / sum(weights) if weights else zero
    return {
      "loss": loss,
      "group_losses": group_losses,
      "feature_losses": feature_losses,
      "feature_counts": feature_counts,
      "feature_support": feature_support,
      "valid_targets": total_count,
      "reliability_support": float(total_support),
    }


class Phase3DLoss(nn.Module):
  """CTC-primary objective with independent auxiliary losses and accounting."""

  def __init__(
    self,
    blank_id,
    *,
    articulatory_weight=0.1,
    boundary_weight=0.05,
    acoustic_weight=0.02,
    acoustic_boundary_weight=0.02,
    boundary_positive_weight=1.0,
    boundary_focal_gamma=None,
    huber_delta=1.0,
    acoustic_groups=None,
    acoustic_group_weights=None,
    acoustic_absolute_reliability=False,
  ):
    super().__init__()
    for name, value in {
      "articulatory": articulatory_weight,
      "boundary": boundary_weight,
      "acoustic": acoustic_weight,
      "acoustic boundary": acoustic_boundary_weight,
    }.items():
      if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {name} loss weight")
    self.blank_id = int(blank_id)
    self.weights = {
      "articulatory": float(articulatory_weight),
      "boundary": float(boundary_weight),
      "acoustic": float(acoustic_weight),
      "acoustic_boundary": float(acoustic_boundary_weight),
    }
    self.positive_weight = float(boundary_positive_weight)
    self.focal_gamma = boundary_focal_gamma
    self.ctc = nn.CTCLoss(blank=self.blank_id, reduction="sum", zero_infinity=False)
    self.reconstruction = AcousticReconstructionLoss(
      acoustic_groups or {}, delta=huber_delta, group_weights=acoustic_group_weights,
      absolute_reliability=acoustic_absolute_reliability,
    )

  def _ctc(self, outputs, batch):
    lengths = batch["input_lengths"]
    target_lengths = batch["target_lengths"]
    eligible = batch.get("ctc_eligible")
    if eligible is None:
      eligible = torch.ones_like(target_lengths, dtype=torch.bool)
    else:
      eligible = eligible.bool()
    sequences = torch.split(batch["targets"], target_lengths.tolist())
    selected = [
      sequence for sequence, use in zip(sequences, eligible, strict=True) if use
    ]
    if not selected:
      return outputs["ipa_logits"].sum() * 0, 0, 0
    chosen_lengths = lengths[eligible]
    chosen_target_lengths = target_lengths[eligible]
    chosen_targets = torch.cat(selected) if selected else batch["targets"][:0]
    offset = 0
    for available, size in zip(
      chosen_lengths.tolist(), chosen_target_lengths.tolist(), strict=True
    ):
      sequence = chosen_targets[offset : offset + size]
      repeats = int((sequence[1:] == sequence[:-1]).sum()) if size > 1 else 0
      if size + repeats > available:
        raise ValueError("Infeasible CTC target reached the Phase 3D loss")
      offset += size
    log_probs = outputs["ipa_logits"][eligible].float().log_softmax(-1).transpose(0, 1)
    raw = self.ctc(log_probs, chosen_targets, chosen_lengths, chosen_target_lengths)
    targets = int(chosen_target_lengths.sum())
    return raw / max(1, targets), targets, int(eligible.sum())

  def _boundary(self, logits, target, valid, reliability=None):
    if logits is None or target is None:
      zero = logits.sum() * 0 if logits is not None else valid.sum() * 0.0
      return zero, 0, 0.0
    keep = valid & torch.isfinite(target)
    weights = torch.ones_like(target)
    if reliability is not None:
      keep &= torch.isfinite(reliability)
      weights = torch.nan_to_num(reliability).clamp(0, 1)
    safe_target = torch.where(keep, target, torch.zeros_like(target)).clamp(0, 1)
    values = F.binary_cross_entropy_with_logits(
      torch.where(keep, logits, torch.zeros_like(logits)),
      safe_target,
      pos_weight=logits.new_tensor(self.positive_weight),
      reduction="none",
    )
    if self.focal_gamma is not None:
      probabilities = torch.sigmoid(logits)
      pt = torch.where(safe_target > 0.5, probabilities, 1 - probabilities)
      values = values * (1 - pt).pow(self.focal_gamma)
    support = weights.masked_fill(~keep, 0).sum()
    return (
      (values * weights.masked_fill(~keep, 0)).sum() / support.clamp_min(1),
      int(keep.sum()),
      float(support.detach()),
    )

  def forward(self, outputs, batch):
    mask = batch["mask"]
    frame = batch["frame_targets"]
    ctc, ctc_targets, ctc_examples = self._ctc(outputs, batch)
    zero = outputs["ipa_logits"].sum() * 0
    art_sum, art_count, components = zero, 0, {}
    for name, logits in outputs.get("articulatory_logits", {}).items():
      target = frame.get(f"articulatory__{name}")
      if target is None:
        continue
      keep = mask & (target != -100)
      count = int(keep.sum())
      if count:
        value = F.cross_entropy(logits[keep], target[keep], reduction="sum")
        art_sum = art_sum + value
        art_count += count
        components[name] = value.detach() / count
    articulatory = art_sum / max(1, art_count)
    boundary, boundary_count, _ = self._boundary(
      outputs.get("boundary_logits"), frame.get("boundary"), mask
    )
    distill, distill_count, distill_support = self._boundary(
      outputs.get("boundary_logits"),
      frame.get("acoustic_boundary"),
      mask,
      frame.get("acoustic_boundary_reliability"),
    )
    predictions = outputs.get("acoustic_predictions", {})
    if predictions and all(
      key in frame
      for key in ("acoustic_targets", "acoustic_valid", "acoustic_reliability")
    ):
      reconstruction = self.reconstruction(
        predictions,
        frame["acoustic_targets"],
        frame["acoustic_valid"],
        frame["acoustic_reliability"],
        frame_mask=mask,
      )
    else:
      reconstruction = {
        "loss": _connected_zero(predictions) if predictions else zero,
        "group_losses": {},
        "feature_losses": {},
        "feature_counts": {},
        "feature_support": {},
        "valid_targets": 0,
        "reliability_support": 0.0,
      }
    acoustic = reconstruction["loss"]
    weighted = {
      "articulatory": self.weights["articulatory"] * articulatory,
      "boundary": self.weights["boundary"] * boundary,
      "acoustic": self.weights["acoustic"] * acoustic,
      "acoustic_boundary": self.weights["acoustic_boundary"] * distill,
    }
    total = ctc + sum(weighted.values(), zero)
    return {
      "total": total,
      "supervised": total,
      "ctc": ctc,
      "articulatory": articulatory,
      "boundary": boundary,
      "acoustic": acoustic,
      "acoustic_boundary": distill,
      "posterior_kl": zero,
      "weighted_posterior_kl": zero,
      "weighted_articulatory": weighted["articulatory"],
      "weighted_boundary": weighted["boundary"],
      "weighted_acoustic": weighted["acoustic"],
      "weighted_acoustic_boundary": weighted["acoustic_boundary"],
      "ctc_targets": ctc_targets,
      "ctc_examples": ctc_examples,
      "articulatory_targets": art_count,
      "boundary_targets": boundary_count,
      "acoustic_targets": reconstruction["valid_targets"],
      "acoustic_reliability_support": reconstruction["reliability_support"],
      "acoustic_boundary_targets": distill_count,
      "acoustic_boundary_reliability_support": distill_support,
      "articulatory_components": components,
      "acoustic_group_components": reconstruction["group_losses"],
      "acoustic_feature_components": reconstruction["feature_losses"],
    }
