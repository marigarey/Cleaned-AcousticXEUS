"""Reference-independent confidence proxies for aligned CTC heads."""

from __future__ import annotations

import numpy as np
from scipy.special import softmax, xlogy


def posterior_features(logits: np.ndarray, blank_id: int) -> dict[str, np.ndarray]:
  values = np.asarray(logits, dtype=np.float64)
  if values.ndim != 2 or values.shape[1] < 2 or not 0 <= blank_id < values.shape[1]:
    raise ValueError("Expected [frame, vocabulary] logits")
  posterior = softmax(values, axis=-1)
  entropy = -xlogy(posterior, posterior).sum(axis=-1)
  top = np.partition(posterior, -2, axis=-1)[:, -2:]
  nonblank = np.arange(values.shape[1]) != blank_id
  nonblank_values = posterior[:, nonblank]
  return {
    "entropy": entropy,
    "normalized_entropy": entropy / np.log(values.shape[1]),
    "blank_probability": posterior[:, blank_id],
    "nonblank_mass": 1.0 - posterior[:, blank_id],
    "top2_margin": top[:, 1] - top[:, 0],
    "maximum_nonblank": nonblank_values.max(axis=-1),
    "temporal_instability": np.r_[
      0.0, 0.5 * np.abs(posterior[1:] - posterior[:-1]).sum(axis=-1)
    ][: len(posterior)],
  }


def head_disagreement(logits: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
  names = tuple(logits)
  values = np.stack([softmax(logits[name], axis=-1) for name in names])
  mean = values.mean(axis=0)
  js = np.mean(
    np.sum(xlogy(values, values) - xlogy(values, mean[None, ...]), axis=-1),
    axis=0,
  )
  agreement = np.mean(
    np.argmax(values, axis=-1) == np.argmax(mean, axis=-1)[None, :], axis=0
  )
  return {"jensen_shannon": js, "argmax_agreement": agreement}


def summarize_uncertainty(
  logits: dict[str, np.ndarray], blank_id: int, valid_mask: np.ndarray | None = None
) -> dict[str, object]:
  mask = (
    np.ones(next(iter(logits.values())).shape[0], dtype=bool)
    if valid_mask is None
    else np.asarray(valid_mask, dtype=bool)
  )
  valid = {name: values[mask] for name, values in logits.items()}
  heads = {}
  for name, values in valid.items():
    heads[name] = {
      key: float(metric.mean()) if len(metric) else None
      for key, metric in posterior_features(values, blank_id).items()
    }
  disagreement = head_disagreement(valid)
  return {
    "heads": heads,
    "head_disagreement": {
      key: float(value.mean()) if len(value) else None
      for key, value in disagreement.items()
    },
    "valid_frames": int(mask.sum()),
  }
