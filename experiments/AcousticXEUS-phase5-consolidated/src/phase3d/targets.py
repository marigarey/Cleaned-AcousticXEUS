"""Boundary target composition and deterministic acoustic target controls."""

from __future__ import annotations

import numpy as np

from src.artifacts import sha256_json


def combine_boundary_targets(
  annotated,
  acoustic,
  acoustic_reliability,
  *,
  mode="combined",
  minimum_reliability=0.25,
  frame_valid=None,
  allow_agreeing_overlap=False,
):
  """Return separate losses while prioritizing verified annotations.

  By default acoustic targets are admitted only where annotations are unknown.
  The opt-in combined policy also admits same-class overlapping evidence; verified
  labels remain unchanged and conflicting pseudo labels stay masked.
  Crop edges and unavailable acoustic measurements stay masked.
  """
  if mode not in {"annotated", "acoustic", "combined"}:
    raise ValueError("Unknown boundary supervision mode")
  annotated = np.asarray(annotated, dtype=np.float32)
  acoustic = np.asarray(acoustic, dtype=np.float32)
  reliability = np.asarray(acoustic_reliability, dtype=np.float32)
  if annotated.shape != acoustic.shape or acoustic.shape != reliability.shape:
    raise ValueError("Boundary supervision arrays must share one geometry")
  valid_frame = (
    np.ones_like(annotated, dtype=bool)
    if frame_valid is None
    else np.asarray(frame_valid, dtype=bool)
  )
  if valid_frame.shape != annotated.shape:
    raise ValueError("Boundary frame mask differs from target geometry")
  verified = np.where(valid_frame, annotated, np.nan)
  pseudo = np.full_like(acoustic, np.nan)
  pseudo_reliability = np.zeros_like(reliability)
  unknown = ~np.isfinite(verified)
  permitted = unknown.copy()
  if mode == "combined" and allow_agreeing_overlap:
    permitted |= np.isfinite(verified) & ((verified >= 0.5) == (acoustic >= 0.5))
  use = (
    valid_frame
    & permitted
    & np.isfinite(acoustic)
    & np.isfinite(reliability)
    & (reliability >= minimum_reliability)
  )
  pseudo[use] = np.clip(acoustic[use], 0, 1)
  pseudo_reliability[use] = np.clip(reliability[use], 0, 1)
  if mode == "annotated":
    pseudo.fill(np.nan)
    pseudo_reliability.fill(0)
  elif mode == "acoustic":
    verified.fill(np.nan)
    use = (
      valid_frame
      & np.isfinite(acoustic)
      & np.isfinite(reliability)
      & (reliability >= minimum_reliability)
    )
    pseudo[use] = np.clip(acoustic[use], 0, 1)
    pseudo_reliability[use] = np.clip(reliability[use], 0, 1)
  return {
    "boundary": verified,
    "acoustic_boundary": pseudo,
    "acoustic_boundary_reliability": pseudo_reliability,
  }


def shuffled_acoustic_targets(values, valid, reliability, *, seed, utterance_id):
  """Deterministically permute valid frame supervision within an utterance."""
  values = np.asarray(values)
  valid = np.asarray(valid)
  reliability = np.asarray(reliability)
  if (
    values.shape != valid.shape or values.shape != reliability.shape or values.ndim != 2
  ):
    raise ValueError(
      "Shuffled acoustic targets require matching [frame, feature] arrays"
    )
  rng = np.random.default_rng(
    int(sha256_json([int(seed), str(utterance_id), "phase3d-shuffle"])[:16], 16)
  )
  order = rng.permutation(len(values))
  return values[order].copy(), valid[order].copy(), reliability[order].copy()
