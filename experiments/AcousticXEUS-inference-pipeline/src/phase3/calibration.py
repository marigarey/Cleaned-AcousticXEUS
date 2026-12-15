"""Numerically stable post-hoc CTC logit calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Calibration:
  temperature: float = 1.0
  blank_bias: float = 0.0
  nonblank_bias: float = 0.0
  blank_odds_scale: float = 1.0

  def validate(self) -> Calibration:
    if not np.isfinite(self.temperature) or self.temperature <= 0:
      raise ValueError("temperature must be finite and positive")
    if not np.isfinite(self.blank_odds_scale) or self.blank_odds_scale <= 0:
      raise ValueError("blank_odds_scale must be finite and positive")
    if not np.isfinite([self.blank_bias, self.nonblank_bias]).all():
      raise ValueError("calibration biases must be finite")
    return self


IDENTITY = Calibration()


def calibrate_logits(
  logits: np.ndarray, blank_id: int, calibration: Calibration = IDENTITY
) -> np.ndarray:
  """Apply temperature, class biases, then blank/nonblank log-odds scaling.

  Adding the same value to blank and nonblank biases is softmax-invariant, so
  only their difference is identifiable. Multiplying blank odds by an odds
  factor is equivalent to adding the natural log of that factor to blank.
  """
  calibration.validate()
  values = np.asarray(logits)
  if values.ndim < 2 or not 0 <= blank_id < values.shape[-1]:
    raise ValueError("Expected [..., frames, vocabulary] logits and valid blank ID")
  if not np.isfinite(values).all():
    raise ValueError("Cannot calibrate non-finite logits")
  result = values.astype(np.float64, copy=True) / calibration.temperature
  nonblank = np.arange(result.shape[-1]) != blank_id
  result[..., blank_id] += calibration.blank_bias + np.log(calibration.blank_odds_scale)
  result[..., nonblank] += calibration.nonblank_bias
  if not np.isfinite(result).all():
    raise ValueError("Calibration produced non-finite logits")
  return result


def calibrate_heads(
  logits: dict[str, np.ndarray],
  blank_id: int,
  *,
  global_calibration: Calibration = IDENTITY,
  per_head: dict[str, Calibration] | None = None,
) -> dict[str, np.ndarray]:
  result = {}
  if per_head and per_head.keys() - logits.keys():
    raise ValueError("Calibration names an unavailable head")
  for name, values in logits.items():
    first = calibrate_logits(values, blank_id, global_calibration)
    result[name] = calibrate_logits(
      first, blank_id, (per_head or {}).get(name, IDENTITY)
    )
  return result
