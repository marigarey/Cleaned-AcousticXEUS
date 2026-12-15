"""Normalized and fully masked Phase 3B multitask objective."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class MultitaskLoss(nn.Module):
  def __init__(
    self,
    blank_id: int,
    *,
    articulatory_weight: float = 0.1,
    boundary_weight: float = 0.05,
    boundary_positive_weight: float = 1.0,
    boundary_focal_gamma: float | None = None,
    posterior_weight: float = 0.0,
    posterior_temperature: float = 1.0,
  ):
    super().__init__()
    self.blank_id = blank_id
    self.articulatory_weight = articulatory_weight
    self.boundary_weight = boundary_weight
    self.boundary_positive_weight = boundary_positive_weight
    self.boundary_focal_gamma = boundary_focal_gamma
    if (
      not math.isfinite(posterior_weight)
      or posterior_weight < 0
      or not math.isfinite(posterior_temperature)
      or posterior_temperature <= 0
    ):
      raise ValueError("Invalid posterior regularization weight or temperature")
    self.posterior_weight = posterior_weight
    self.posterior_temperature = posterior_temperature
    self.ctc = nn.CTCLoss(blank=blank_id, reduction="sum", zero_infinity=False)

  def forward(self, outputs: dict, batch: dict) -> dict[str, torch.Tensor | int]:
    lengths = batch["input_lengths"]
    targets = batch["targets"]
    target_lengths = batch["target_lengths"]
    minimum = []
    offset = 0
    for size in target_lengths.tolist():
      sequence = targets[offset : offset + size]
      repeats = int((sequence[1:] == sequence[:-1]).sum()) if size > 1 else 0
      minimum.append(size + repeats)
      offset += size
    if any(
      required > available
      for required, available in zip(minimum, lengths.tolist(), strict=True)
    ):
      raise ValueError("Infeasible CTC target reached the loss")
    log_probs = outputs["ipa_logits"].float().log_softmax(-1).transpose(0, 1)
    raw_ctc = self.ctc(log_probs, targets, lengths, target_lengths)
    ctc_denominator = max(1, int(target_lengths.sum()))
    ctc = raw_ctc / ctc_denominator

    art_sum = outputs["ipa_logits"].sum() * 0
    art_count = 0
    art_components = {}
    for name, logits in outputs["articulatory_logits"].items():
      target = batch["frame_targets"].get(f"articulatory__{name}")
      if target is None:
        continue
      valid = batch["mask"] & (target != -100)
      count = int(valid.sum())
      if count:
        value = F.cross_entropy(logits[valid], target[valid], reduction="sum")
        art_sum = art_sum + value
        art_count += count
        art_components[name] = value.detach() / count
    articulatory = art_sum / max(1, art_count)

    boundary_sum = outputs["ipa_logits"].sum() * 0
    boundary_count = 0
    if outputs["boundary_logits"] is not None:
      target = batch["frame_targets"].get("boundary")
      if target is not None:
        valid = batch["mask"] & torch.isfinite(target)
        boundary_count = int(valid.sum())
        if boundary_count:
          values = F.binary_cross_entropy_with_logits(
            outputs["boundary_logits"][valid],
            target[valid],
            pos_weight=torch.tensor(
              self.boundary_positive_weight,
              device=outputs["ipa_logits"].device,
            ),
            reduction="none",
          )
          if self.boundary_focal_gamma is not None:
            probabilities = torch.sigmoid(outputs["boundary_logits"][valid])
            pt = torch.where(target[valid] > 0.5, probabilities, 1 - probabilities)
            values = values * (1 - pt).pow(self.boundary_focal_gamma)
          boundary_sum = values.sum()
    boundary = boundary_sum / max(1, boundary_count)
    supervised = (
      ctc + self.articulatory_weight * articulatory + self.boundary_weight * boundary
    )
    posterior = ctc.new_zeros(())
    if self.posterior_weight:
      logits = outputs["ipa_logits"]
      teacher = batch["frame_targets"]["teacher_log_probs"]
      if teacher.shape != logits.shape:
        raise ValueError("Teacher and student frame distributions are incompatible")
      mask = batch["mask"]
      temperature = self.posterior_temperature
      student_logp = (logits[mask].float() / temperature).log_softmax(-1)
      teacher_probs = (teacher.detach()[mask].float() / temperature).softmax(-1)
      posterior = F.kl_div(student_logp, teacher_probs, reduction="batchmean")
      posterior = posterior * temperature**2
    return {
      "total": supervised + self.posterior_weight * posterior,
      "supervised": supervised,
      "posterior_kl": posterior,
      "weighted_posterior_kl": self.posterior_weight * posterior,
      "ctc": ctc,
      "articulatory": articulatory,
      "boundary": boundary,
      "weighted_articulatory": self.articulatory_weight * articulatory,
      "weighted_boundary": self.boundary_weight * boundary,
      "ctc_targets": int(target_lengths.sum()),
      "articulatory_targets": art_count,
      "boundary_targets": boundary_count,
      "articulatory_components": art_components,
    }
