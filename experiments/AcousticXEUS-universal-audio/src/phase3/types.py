"""Validated interchange types for decoder-only Phase 3A experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

HEADS = ("4", "8", "12", "final")
REPRESENTATIONS = ("frontend", "4", "8", "12", "final")


@dataclass(frozen=True)
class CTCOutput:
  """One utterance from one unchanged, self-conditioned backbone forward."""

  logits: dict[str, np.ndarray]
  representations: dict[str, np.ndarray]
  valid_mask: np.ndarray
  frame_timestamps_sec: np.ndarray
  vocabulary: tuple[str, ...]
  blank_id: int
  blank_token: str
  sample_rate: int
  duration_sec: float
  stride_samples: int
  receptive_field_samples: int
  metadata: dict[str, Any]

  def validate(self) -> CTCOutput:
    if not self.vocabulary or not 0 <= self.blank_id < len(self.vocabulary):
      raise ValueError("Invalid CTC vocabulary or blank ID")
    if self.vocabulary[self.blank_id] != self.blank_token:
      raise ValueError("Blank token metadata disagrees with vocabulary")
    if (
      self.sample_rate <= 0
      or self.duration_sec <= 0
      or not np.isfinite(self.duration_sec)
      or self.stride_samples <= 0
      or self.receptive_field_samples <= 0
    ):
      raise ValueError("Invalid audio geometry")
    if self.valid_mask.ndim != 1 or self.valid_mask.dtype != np.bool_:
      raise ValueError("valid_mask must be a one-dimensional boolean array")
    frames = len(self.valid_mask)
    if (
      self.frame_timestamps_sec.shape != (frames,)
      or not np.isfinite(self.frame_timestamps_sec).all()
    ):
      raise ValueError("Frame timestamps and valid mask are not aligned")
    if frames and not np.all(np.diff(self.frame_timestamps_sec) > 0):
      raise ValueError("Frame timestamps must be strictly increasing")
    if not self.logits and not self.representations:
      raise ValueError("At least one CTC head or representation is required")
    for name, values in self.logits.items():
      if values.shape != (frames, len(self.vocabulary)):
        raise ValueError(f"CTC head {name!r} has incompatible shape {values.shape}")
      if not np.isfinite(values).all():
        raise ValueError(f"CTC head {name!r} contains non-finite logits")
    for name, values in self.representations.items():
      if values.ndim != 2 or values.shape[0] != frames:
        raise ValueError(
          f"Representation {name!r} is not aligned to {frames} CTC frames"
        )
      if not np.isfinite(values).all():
        raise ValueError(f"Representation {name!r} contains non-finite values")
    return self

  @property
  def valid_frames(self) -> int:
    return int(self.valid_mask.sum())

  def decoder_view(self) -> dict[str, np.ndarray]:
    """Return only valid logits; hidden states are deliberately not copied."""
    return {name: value[self.valid_mask] for name, value in self.logits.items()}
