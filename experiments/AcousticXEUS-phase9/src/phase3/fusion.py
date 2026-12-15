"""Static posterior, geometric, and logit pooling for aligned CTC heads."""

from __future__ import annotations

import numpy as np
from scipy.special import log_softmax, logsumexp


def normalize_weights(
  weights: dict[str, float] | np.ndarray, heads: tuple[str, ...]
) -> np.ndarray:
  values = (
    np.asarray([weights[name] for name in heads], dtype=np.float64)
    if isinstance(weights, dict)
    else np.asarray(weights, dtype=np.float64)
  )
  if values.shape != (len(heads),) or not np.isfinite(values).all():
    raise ValueError("Fusion weights must provide one finite value per head")
  if np.any(values < 0) or values.max(initial=0) <= 0:
    raise ValueError("Fusion weights must be nonnegative with a positive sum")
  values = values / values.max()
  return values / values.sum()


def _stack(logits: dict[str, np.ndarray], heads: tuple[str, ...]) -> np.ndarray:
  if (
    not heads
    or len(set(heads)) != len(heads)
    or any(name not in logits for name in heads)
  ):
    raise ValueError("Requested fusion heads are unavailable")
  shapes = {logits[name].shape for name in heads}
  if len(shapes) != 1:
    raise ValueError(f"CTC heads are not frame/vocabulary aligned: {shapes}")
  values = np.stack([np.asarray(logits[name]) for name in heads])
  if values.ndim != 3 or not np.isfinite(values).all():
    raise ValueError("Fusion expects finite [head, frame, vocabulary] logits")
  return values.astype(np.float64)


def fuse_logits(
  logits: dict[str, np.ndarray],
  *,
  heads: tuple[str, ...],
  weights: dict[str, float] | np.ndarray,
  method: str = "probability",
) -> np.ndarray:
  """Return normalized log probabilities for every fusion method."""
  values = _stack(logits, heads)
  w = normalize_weights(weights, heads)[:, None, None]
  if method == "probability":
    pooled = logsumexp(log_softmax(values, axis=-1), b=w, axis=0)
  elif method == "log_probability":
    pooled = np.sum(w * log_softmax(values, axis=-1), axis=0)
  elif method == "logit":
    pooled = np.sum(w * values, axis=0)
  else:
    raise ValueError(f"Unknown fusion method {method!r}")
  return pooled - logsumexp(pooled, axis=-1, keepdims=True)


def fuse_dynamic(
  logits: dict[str, np.ndarray],
  *,
  heads: tuple[str, ...],
  frame_weights: np.ndarray,
) -> np.ndarray:
  """Arithmetic posterior pooling with normalized per-frame head weights."""
  values = _stack(logits, heads)
  weights = np.asarray(frame_weights, dtype=np.float64)
  if weights.shape == (len(heads),):
    weights = np.broadcast_to(weights, (values.shape[1], len(heads)))
  if weights.shape != (values.shape[1], len(heads)):
    raise ValueError("Dynamic weights must have shape [frame, head]")
  if np.any(weights < 0) or not np.isfinite(weights).all():
    raise ValueError("Dynamic weights must be finite and nonnegative")
  scales = weights.max(axis=-1, keepdims=True)
  if np.any(scales <= 0):
    raise ValueError("Every frame must assign positive total fusion weight")
  weights = weights / scales
  weights = (weights / weights.sum(axis=-1, keepdims=True)).T[..., None]
  pooled = logsumexp(log_softmax(values, axis=-1), b=weights, axis=0)
  return pooled - logsumexp(pooled, axis=-1, keepdims=True)
