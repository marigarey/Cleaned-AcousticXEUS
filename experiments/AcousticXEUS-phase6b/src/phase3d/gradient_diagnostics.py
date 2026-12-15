"""Read-only, per-microbatch diagnostics on shared Phase 3D adapter gradients."""

from __future__ import annotations

import math
import statistics
from itertools import combinations

import torch

# The Phase3DModel uses fusion (and, for D-pm, capacity) before all heads.
_TASK_SUPPORT = {
  "ctc": ("ctc_targets",),
  "articulatory": ("articulatory_targets",),
  "boundary": ("boundary_targets",),
  "acoustic": ("acoustic_targets", "acoustic_reliability_support"),
  "acoustic_boundary": (
    "acoustic_boundary_targets", "acoustic_boundary_reliability_support"
  ),
}


def _shared(model):
  return [
    (name, value)
    for name, value in model.named_parameters()
    if value.requires_grad and name.startswith(("fusion.", "capacity."))
  ]


def measure(model, losses, weights, *, batch_index, optimizer_updates):
  """Measure the existing graph without changing .grad, RNG or the objective.

  Raw gradients are computed once per enabled, supported task. Positive loss
  weights scale their norms; cosine is unchanged by positive scalar weighting.
  Measurements are before accumulation scaling and clipping, not optimizer steps.
  """
  named = _shared(model)
  parameters = [value for _, value in named]
  tasks, vectors = {}, {}
  for task, support_keys in _TASK_SUPPORT.items():
    weight = 1.0 if task == "ctc" else float(weights.get(task, 0.0))
    if not math.isfinite(weight) or weight < 0:
      raise ValueError(f"Invalid diagnostic weight for {task}")
    support = {}
    for key in support_keys:
      value = float(losses.get(key, 0))
      support[key] = value if math.isfinite(value) else None
    entry = {
      "weight": weight,
      "support": support,
      "status": "disabled",
      "raw_norm": None,
      "weighted_norm": None,
      "connected_parameter_tensors": 0,
      "weighted_to_ctc_ratio": None,
    }
    tasks[task] = entry
    if weight == 0:
      continue
    if not all(value is not None and value > 0 for value in support.values()):
      entry["status"] = "no_support"
      continue
    if not parameters:
      entry["status"] = "no_shared_parameters"
      continue
    loss = losses.get(task)
    if not torch.is_tensor(loss) or not loss.requires_grad:
      entry["status"] = "disconnected"
      continue
    gradients = torch.autograd.grad(
      loss, parameters, retain_graph=True, allow_unused=True
    )
    connected = sum(value is not None for value in gradients)
    entry["connected_parameter_tensors"] = connected
    if not connected:
      entry["status"] = "disconnected"
      continue
    # Preserve a common parameter coordinate system when tasks use different
    # subsets. Float64 reductions avoid avoidable cancellation/underflow.
    vector = torch.cat([
      (torch.zeros_like(parameter) if gradient is None else gradient.detach())
      .reshape(-1).to(dtype=torch.float64)
      for parameter, gradient in zip(parameters, gradients, strict=True)
    ])
    norm = float(torch.linalg.vector_norm(vector))
    if not math.isfinite(norm) or not math.isfinite(weight * norm):
      entry["status"] = "nonfinite_gradient"
      continue
    entry.update(status="ok" if norm > 0 else "zero_gradient",
                 raw_norm=norm, weighted_norm=weight * norm)
    if norm > 0:
      vectors[task] = vector / norm

  ctc = tasks["ctc"]["weighted_norm"]
  if ctc is not None and ctc > 0:
    for task, entry in tasks.items():
      norm = entry["weighted_norm"]
      if task != "ctc" and norm is not None:
        ratio = norm / ctc
        entry["weighted_to_ctc_ratio"] = ratio if math.isfinite(ratio) else None

  pairs = {}
  for left, right in combinations(tasks, 2):
    value = None
    if left in vectors and right in vectors:
      value = max(-1.0, min(1.0, float(torch.dot(vectors[left], vectors[right]))))
    pairs[f"{left}__{right}"] = value
  return {
    "batch_index": int(batch_index),
    "optimizer_updates_before_batch": int(optimizer_updates),
    "scope": "shared_adapter_pre_accumulation_pre_clip",
    "shared_parameter_count": sum(p.numel() for p in parameters),
    "tasks": tasks,
    "cosines": pairs,
  }


def _stats(values):
  values = [value for value in values if value is not None]
  return {
    "count": len(values),
    "mean": statistics.fmean(values) if values else None,
    "median": statistics.median(values) if values else None,
    "min": min(values) if values else None,
    "max": max(values) if values else None,
  }


def summarize(samples):
  """JSON-safe epoch report; null denotes unavailable, never a fabricated zero."""
  tasks, pairs = {}, {}
  for task in _TASK_SUPPORT:
    entries = [sample["tasks"][task] for sample in samples]
    statuses = {}
    for entry in entries:
      status = entry["status"]
      statuses[status] = statuses.get(status, 0) + 1
    tasks[task] = {
      "statuses": statuses,
      **{key: _stats([entry[key] for entry in entries]) for key in (
        "raw_norm", "weighted_norm", "weighted_to_ctc_ratio"
      )},
      "support_totals": {
        key: sum(entry["support"][key] or 0 for entry in entries)
        for key in _TASK_SUPPORT[task]
      },
    }
  for left, right in combinations(_TASK_SUPPORT, 2):
    name = f"{left}__{right}"
    values = [sample["cosines"][name] for sample in samples]
    valid = [value for value in values if value is not None]
    pairs[name] = {
      **_stats(values),
      "negative_fraction": sum(value < 0 for value in valid) / len(valid) if valid else None,
    }
  return {
    "schema": "phase3d-shared-gradient-diagnostics-v1",
    "sampled_microbatches": len(samples),
    "scope": "shared_adapter_pre_accumulation_pre_clip",
    "tasks": tasks,
    "cosines": pairs,
    "samples": samples,
  }
