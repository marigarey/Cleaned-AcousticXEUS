"""Teacher/student loss and cache contracts; this module never starts training."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DistillationWeights:
  ctc: float = 1.0
  posterior: float = 0.0
  hidden: float = 0.0
  articulatory: float = 0.0
  temperature: float = 1.0

  def validate(self) -> None:
    values = (self.ctc, self.posterior, self.hidden, self.articulatory)
    if any(value < 0 for value in values) or not any(value > 0 for value in values):
      raise ValueError("Distillation weights must be nonnegative with one active loss")
    if self.temperature <= 0:
      raise ValueError("Distillation temperature must be positive")


def distillation_loss(
  *,
  student_logits,
  mask,
  weights: DistillationWeights,
  ctc_loss=None,
  teacher_logits=None,
  student_hidden=None,
  teacher_hidden=None,
  articulatory_loss=None,
):
  """Combine supplied supervised and teacher signals on the same valid frames."""
  import torch.nn.functional as functional

  weights.validate()
  total = student_logits.new_zeros(())
  parts = {}
  if weights.ctc:
    if ctc_loss is None:
      raise ValueError("An externally computed CTC loss is required")
    parts["ctc"] = ctc_loss
    total = total + weights.ctc * ctc_loss
  if weights.posterior:
    if teacher_logits is None or teacher_logits.shape != student_logits.shape:
      raise ValueError("Teacher and student posterior shapes must match")
    temperature = weights.temperature
    student = functional.log_softmax(student_logits[mask] / temperature, dim=-1)
    teacher = functional.softmax(teacher_logits[mask].detach() / temperature, dim=-1)
    posterior = (
      functional.kl_div(student, teacher, reduction="batchmean") * temperature**2
    )
    parts["posterior"] = posterior
    total = total + weights.posterior * posterior
  if weights.hidden:
    if (
      student_hidden is None
      or teacher_hidden is None
      or student_hidden.shape != teacher_hidden.shape
    ):
      raise ValueError("Teacher and student hidden-state shapes must match")
    hidden = functional.mse_loss(student_hidden[mask], teacher_hidden[mask].detach())
    parts["hidden"] = hidden
    total = total + weights.hidden * hidden
  if weights.articulatory:
    if articulatory_loss is None:
      raise ValueError("Articulatory supervision loss is required")
    parts["articulatory"] = articulatory_loss
    total = total + weights.articulatory * articulatory_loss
  return total, parts


def validate_teacher_cache(
  metadata_path: str | Path,
  *,
  expected_checkpoint_sha256: str,
  expected_cohort_fingerprint: str,
) -> dict:
  """Verify provenance before cached representations or posteriors are consumed."""
  path = Path(metadata_path)
  payload = json.loads(path.read_text())
  required = {
    "checkpoint_sha256",
    "cohort_fingerprint",
    "artifact",
    "artifact_sha256",
    "kind",
  }
  if required - payload.keys():
    raise ValueError("Teacher cache metadata is incomplete")
  if payload["checkpoint_sha256"] != expected_checkpoint_sha256:
    raise ValueError("Teacher cache checkpoint mismatch")
  if payload["cohort_fingerprint"] != expected_cohort_fingerprint:
    raise ValueError("Teacher cache cohort mismatch")
  artifact = path.parent / payload["artifact"]
  actual = hashlib.sha256(artifact.read_bytes()).hexdigest()
  if actual != payload["artifact_sha256"]:
    raise ValueError("Teacher cache artifact fingerprint mismatch")
  if payload["kind"] not in {"representations", "posteriors"}:
    raise ValueError("Unknown teacher cache kind")
  return payload
