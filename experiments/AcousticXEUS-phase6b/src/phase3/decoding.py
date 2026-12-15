"""Token-preserving greedy and standard CTC prefix-beam decoding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import log_softmax


@dataclass(frozen=True)
class Decoded:
  token_ids: tuple[int, ...]
  tokens: tuple[str, ...]
  score: float
  frame_token_ids: tuple[int, ...] | None = None

  @property
  def raw_phones(self) -> str:
    return "/".join(self.tokens)

  @property
  def processed_ipa(self) -> str:
    return "".join(
      token
      for token in self.tokens
      if not (token.startswith("<") and token.endswith(">"))
    ).strip()


def _valid(logits: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
  values = np.asarray(logits)
  if values.ndim != 2:
    raise ValueError("Decoder expects [frame, vocabulary] logits")
  if mask is not None:
    valid = np.asarray(mask)
    if valid.shape != (len(values),) or valid.dtype != np.bool_:
      raise ValueError("Decoder mask must be boolean and frame-aligned")
    values = values[valid]
  if not np.isfinite(values).all():
    raise ValueError("Decoder expects finite logits in valid frames")
  return values


def greedy_decode(
  logits: np.ndarray,
  vocabulary: tuple[str, ...],
  blank_id: int,
  *,
  valid_mask: np.ndarray | None = None,
) -> Decoded:
  values = _valid(logits, valid_mask)
  if values.shape[1] != len(vocabulary) or not 0 <= blank_id < len(vocabulary):
    raise ValueError("Vocabulary metadata disagrees with logits")
  if not len(values):
    return Decoded((), (), 0.0, ())
  ids = np.argmax(values, axis=-1)
  kept = [
    int(token)
    for index, token in enumerate(ids)
    if token != blank_id and (index == 0 or token != ids[index - 1])
  ]
  scores = log_softmax(values, axis=-1)
  score = float(scores[np.arange(len(ids)), ids].sum())
  return Decoded(tuple(kept), tuple(vocabulary[i] for i in kept), score, tuple(ids))


def prefix_beam_decode(
  logits: np.ndarray,
  vocabulary: tuple[str, ...],
  blank_id: int,
  *,
  beam_width: int = 10,
  token_prune: int | None = None,
  valid_mask: np.ndarray | None = None,
) -> Decoded:
  """Graves CTC prefix beam search in log space, without lexical constraints."""
  if beam_width < 1 or token_prune is not None and token_prune < 1:
    raise ValueError("Beam width and token pruning must be positive")
  values = _valid(logits, valid_mask)
  if values.shape[1] != len(vocabulary) or not 0 <= blank_id < len(vocabulary):
    raise ValueError("Vocabulary metadata disagrees with logits")
  logp = log_softmax(values.astype(np.float64), axis=-1)
  neg_inf = -np.inf
  beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}
  for frame in logp:
    candidates = np.arange(len(frame))
    if token_prune is not None and token_prune < len(frame):
      candidates = np.argsort(-frame, kind="stable")[:token_prune]
      if blank_id not in candidates:
        candidates = np.r_[candidates, blank_id]
    next_beam: dict[tuple[int, ...], tuple[float, float]] = {}

    def add(
      prefix: tuple[int, ...],
      blank: float = neg_inf,
      nonblank: float = neg_inf,
      *,
      states=next_beam,
    ):
      if blank == neg_inf and nonblank == neg_inf:
        return
      old_blank, old_nonblank = states.get(prefix, (neg_inf, neg_inf))
      states[prefix] = (
        float(np.logaddexp(old_blank, blank)),
        float(np.logaddexp(old_nonblank, nonblank)),
      )

    for prefix, (p_blank, p_nonblank) in beam.items():
      total = float(np.logaddexp(p_blank, p_nonblank))
      for token in candidates:
        token = int(token)
        if token == blank_id:
          add(prefix, blank=total + frame[token])
        elif prefix and token == prefix[-1]:
          # Repeating without a blank stays the same collapsed prefix.
          add(prefix, nonblank=p_nonblank + frame[token])
          # Repeating after blank creates a distinct repeated output token.
          add(prefix + (token,), nonblank=p_blank + frame[token])
        else:
          add(prefix + (token,), nonblank=total + frame[token])
    beam = dict(
      sorted(
        next_beam.items(),
        key=lambda item: (-np.logaddexp(*item[1]), item[0]),
      )[:beam_width]
    )
  prefix, state = next(iter(beam.items()))
  return Decoded(
    prefix, tuple(vocabulary[i] for i in prefix), float(np.logaddexp(*state))
  )
