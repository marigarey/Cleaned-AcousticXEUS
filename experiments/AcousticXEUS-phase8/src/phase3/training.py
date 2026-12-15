"""Train a small posterior gate against explicitly valid CTC sequences."""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch

from src.evaluation.ipa import phone_aware_normalize

from .adaptive import (
  GatingNetwork,
  ctc_gating_loss,
  feature_names,
  gating_features,
  smooth_weights,
)


def ctc_target(reference, vocabulary, blank_id, frames):
  mapping = {}
  for index, token in enumerate(vocabulary):
    if index != blank_id and not token.startswith("<"):
      mapping.setdefault(phone_aware_normalize(token), []).append(index)
  targets = []
  for token in reference:
    choices = mapping.get(phone_aware_normalize(token), [])
    if len(choices) != 1:
      return None, "unsupported_or_ambiguous_phone"
    targets.append(choices[0])
  if not targets:
    return None, "empty_or_unknown_target"
  minimum = len(targets) + sum(
    a == b for a, b in zip(targets[:-1], targets[1:], strict=True)
  )
  if minimum > frames:
    return None, "ctc_target_too_long"
  return targets, None


def train_gate(records, cache, vocabulary, blank_id, heads, settings, device, seed):
  selected = settings.get("features", list(feature_names(heads)))
  options = {
    "hidden_dim": settings.get("hidden_dim", 16),
    "utterance_level": settings.get("utterance_level", False),
    "input_dim": len(selected),
  }
  epochs = int(settings.get("epochs", 2))
  if epochs < 1:
    raise ValueError("Gate training needs at least one epoch")
  torch.manual_seed(seed)
  rng = np.random.default_rng(seed)
  gate = GatingNetwork(heads, **options).to(device)
  optimizer = torch.optim.AdamW(
    gate.parameters(), lr=settings.get("learning_rate", 0.005)
  )
  history = []
  for _ in range(epochs):
    rejected = Counter()
    losses = []
    for index in rng.permutation(len(records)):
      record = records[index]
      if record["cohort"] == "known_span" and not settings.get(
        "train_on_known_spans", False
      ):
        rejected["partial_supervision"] += 1
        continue
      if not cache.has_valid(record["utt_id"]):
        rejected["cache_missing_or_invalid"] += 1
        continue
      logits, mask, _, _ = cache.read(record["utt_id"])
      targets, reason = ctc_target(
        record["reference"], vocabulary, blank_id, int(mask.sum())
      )
      if reason:
        rejected[reason] += 1
        continue
      heads_np = {name: logits[name][mask] for name in heads}
      features = gating_features(heads_np, blank_id, record["duration_sec"], selected)
      weights = gate(torch.from_numpy(features).unsqueeze(0).to(device))
      frozen = {
        name: torch.from_numpy(values).unsqueeze(0).to(device)
        for name, values in heads_np.items()
      }
      loss = ctc_gating_loss(
        frozen,
        weights,
        torch.tensor(targets, device=device),
        torch.tensor([int(mask.sum())]),
        torch.tensor([len(targets)]),
        blank_id,
        heads,
      )
      if not torch.isfinite(loss):
        raise RuntimeError("Gate loss is nonfinite despite a feasible CTC target")
      optimizer.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(gate.parameters(), 5.0)
      optimizer.step()
      losses.append(loss.item())
    history.append(
      {
        "used": len(losses),
        "rejected": dict(rejected),
        "mean_ctc_loss": float(np.mean(losses)) if losses else None,
      }
    )
  if not history[-1]["used"]:
    return {"status": "no_valid_targets", "history": history}
  return {
    "status": "trained",
    "seed": seed,
    "heads": list(heads),
    "network": options,
    "features": selected,
    "history": history,
    "parameters": sum(p.numel() for p in gate.parameters()),
    "state_dict": {
      key: value.detach().cpu().tolist() for key, value in gate.state_dict().items()
    },
    "smoothing_radius": settings.get("smoothing_radius", 0),
  }


def restore_gate(artifact):
  gate = GatingNetwork(tuple(artifact["heads"]), **artifact["network"])
  gate.load_state_dict(
    {name: torch.tensor(value) for name, value in artifact["state_dict"].items()}
  )
  gate.selected_features = artifact["features"]
  return gate.eval()


def infer_gate(gate, logits, blank_id, duration_sec, smoothing_radius=0):
  features = gating_features(
    {name: logits[name] for name in gate.heads},
    blank_id,
    duration_sec,
    gate.selected_features,
  )
  if not len(features):
    return np.empty((0, len(gate.heads)))
  with torch.inference_mode():
    weights = gate(torch.from_numpy(features).unsqueeze(0))[0].numpy()
  return smooth_weights(weights, smoothing_radius)
