"""CTC-anchored, per-microbatch auxiliary gradient budgeting (U7)."""
from __future__ import annotations

import math
from .gradient_diagnostics import measure


def budget_weights(weights, sample, ratio=0.25):
  """Bound the SUM of auxiliary shared gradient norms to ratio * CTC norm.

  Only attenuate historical weights, never amplify weak/unreliable targets.
  No CTC gradient: keep the original weights (auxiliary-only batches).
  """
  if not math.isfinite(ratio) or not 0 < ratio <= 1:
    raise ValueError("Invalid auxiliary gradient budget")
  tasks = sample["tasks"]
  effective = dict(weights)
  ctc = tasks["ctc"]
  if ctc["status"] != "ok":
    return effective
  norms = []
  for name, weight in weights.items():
    task = tasks[name]
    if weight and task["status"] == "nonfinite_gradient":
      raise RuntimeError(f"Nonfinite auxiliary gradient: {name}")
    if task["status"] == "ok":
      norms.append(weight * task["raw_norm"])
  total = sum(norms)
  scale = min(1.0, ratio * ctc["raw_norm"] / total) if total else 1.0
  return {name: weight * scale for name, weight in weights.items()}


def adapt(model, losses, weights, *, batch_index, optimizer_updates):
  sample = measure(model, losses, weights, batch_index=batch_index,
                   optimizer_updates=optimizer_updates)
  if sample["tasks"]["ctc"]["status"] == "nonfinite_gradient":
    raise RuntimeError("Nonfinite CTC gradient")
  effective = budget_weights(weights, sample)
  result = dict(losses)
  total = losses["ctc"]
  for name, weight in effective.items():
    value = losses[name] * weight
    result["weighted_" + name] = value
    total = total + value
    entry = sample["tasks"][name]
    entry["base_weight"] = weights[name]
    entry["weight"] = weight
    if entry["raw_norm"] is not None:
      entry["weighted_norm"] = weight * entry["raw_norm"]
      ctc_norm = sample["tasks"]["ctc"]["raw_norm"]
      entry["weighted_to_ctc_ratio"] = entry["weighted_norm"] / ctc_norm if ctc_norm else None
  result["total"] = result["supervised"] = total
  if not total.isfinite():
    raise RuntimeError("Nonfinite adaptive objective")
  return result, sample
