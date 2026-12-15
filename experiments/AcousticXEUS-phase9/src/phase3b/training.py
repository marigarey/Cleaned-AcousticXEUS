"""Deterministic lightweight training and resumable checkpointing."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.artifacts import atomic_write_text, sha256_json
from src.phase3.training import ctc_target

from .data import FrameBudgetBatchSampler, collate_sequences, forward_batch
from .evaluation import _to_device, evaluate_model, language_deltas
from .losses import MultitaskLoss


def seed_everything(seed: int, deterministic: bool = True):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
  if deterministic:
    torch.use_deterministic_algorithms(True, warn_only=True)


def _rng_state(device):
  return {
    "python": random.getstate(),
    "numpy": np.random.get_state(),
    "torch": torch.random.get_rng_state(),
    "cuda": torch.cuda.get_rng_state_all() if str(device).startswith("cuda") else None,
  }


def _restore_rng(state):
  random.setstate(state["python"])
  np.random.set_state(state["numpy"])
  torch.random.set_rng_state(state["torch"])
  if state["cuda"] is not None:
    torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: str | Path, payload: dict):
  destination = Path(path)
  destination.parent.mkdir(parents=True, exist_ok=True)
  descriptor, temporary = tempfile.mkstemp(
    prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
  )
  os.close(descriptor)
  try:
    with open(temporary, "wb") as stream:
      torch.save(payload, stream)
    Path(temporary).replace(destination)
  except BaseException:
    Path(temporary).unlink(missing_ok=True)
    raise


def load_checkpoint(path, model, optimizer=None, scheduler=None, *, device="cpu"):
  payload = torch.load(path, map_location=device, weights_only=False)
  model.load_state_dict(payload["model"])
  if optimizer is not None and "optimizer" in payload:
    optimizer.load_state_dict(payload["optimizer"])
  if scheduler is not None and "scheduler" in payload:
    scheduler.load_state_dict(payload["scheduler"])
  return payload


def sampling_weights(records, strategy):
  if strategy == "uniform":
    return None
  fields = {"language": "language", "recording": "recording_cluster"}
  if strategy not in fields:
    raise ValueError("Sampling must be uniform, language, or recording")
  keys = [row[fields[strategy]] for row in records]
  counts = Counter(keys)
  return [1 / (len(counts) * counts[key]) for key in keys]


def training_plan(records, lengths, settings):
  epochs = int(settings.get("epochs", 10))
  accumulation = int(settings.get("gradient_accumulation", 1))
  frame_budget = int(settings.get("frame_budget", 12000))
  if epochs < 1 or accumulation < 1:
    raise ValueError("Training epochs and gradient accumulation must be positive")
  sampler = FrameBudgetBatchSampler(
    lengths,
    frame_budget,
    shuffle=True,
    seed=int(settings.get("seed", 3001)),
    weights=sampling_weights(records, settings.get("sampling", "uniform")),
    cohorts=[row["cohort"] for row in records],
    known_spans_per_full=settings.get("known_spans_per_full")
    if settings.get("require_known_span")
    else None,
  )
  if sampler.weights is None and sampler.known_spans_per_full is None:
    batches = [len(sampler)] * epochs
  else:
    batches = [len(sampler.batches_for(epoch)) for epoch in range(epochs)]
  return sampler, batches, sum(math.ceil(count / accumulation) for count in batches)


def train_model(
  model,
  train_dataset,
  validation_dataset,
  vocabulary,
  blank_id,
  output: str | Path,
  settings: dict,
  *,
  device="cpu",
  resume=False,
  validation_baseline=None,
):
  phase3d = hasattr(model, "acoustic_heads")
  shared_diagnostics = phase3d and bool(settings.get("gradient_diagnostics", False))
  if shared_diagnostics:
    from src.phase3d.gradient_diagnostics import measure, summarize

    diagnostic_interval = int(settings.get("gradient_diagnostics_interval", 5))
    diagnostic_limit = int(settings.get("gradient_diagnostics_max_batches", 16))
    if diagnostic_interval < 1 or diagnostic_limit < 1:
      raise ValueError("Gradient diagnostic interval and limit must be positive")
  root = Path(output)
  checkpoints = root / "checkpoints"
  root.mkdir(parents=True, exist_ok=True)
  seed = int(settings.get("seed", 3001))
  seed_everything(seed)
  model.to(device)
  optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=float(settings.get("learning_rate", 0.001)),
    weight_decay=float(settings.get("weight_decay", 0.01)),
  )
  epochs = int(settings.get("epochs", 10))
  if epochs < 1:
    raise ValueError("Training epochs must be positive")
  lengths = []
  admitted = []
  rejected = Counter()
  verified_counts = getattr(train_dataset.cache, "frame_counts", None)
  for row in train_dataset.records:
    key = row["utt_id"]
    frames = (
      int(train_dataset.cache.read(key)["valid_mask"].sum())
      if verified_counts is None
      else verified_counts[key]
    )
    _, reason = ctc_target(row["reference"], vocabulary, blank_id, frames)
    if reason:
      rejected[reason] += 1
    if reason is None or (phase3d and settings.get("allow_auxiliary_only", False)):
      admitted.append(row)
      lengths.append(frames)
  if not admitted:
    raise ValueError("No CTC-feasible training examples")
  cohort_counts = Counter(row["cohort"] for row in admitted)
  if settings.get("require_known_span") and not cohort_counts.get("known_span"):
    raise ValueError("No CTC-feasible known spans for the selected training ablation")
  train_dataset.records = admitted
  training_counts = Counter(row["language"] for row in admitted)
  sampling = settings.get("sampling", "uniform")
  sampler, epoch_batches, total_steps = training_plan(admitted, lengths, settings)
  expected = settings.get("expected_optimizer_updates")
  if expected is not None and (
    (rejected and not settings.get("allow_auxiliary_only", False))
    or total_steps != expected
  ):
    raise ValueError("Cached training admission differs from the readiness plan")
  loader_rng = torch.Generator()
  collate = collate_sequences
  if phase3d:
    from src.phase3d.data import collate_sequences as phase3d_collate

    collate = phase3d_collate
  loader = DataLoader(
    train_dataset,
    batch_sampler=sampler,
    collate_fn=collate,
    num_workers=int(settings.get("workers", 0)),
    generator=loader_rng,
  )
  accumulation = int(settings.get("gradient_accumulation", 1))
  if accumulation < 1:
    raise ValueError("Gradient accumulation must be positive")
  checkpoint_interval = int(settings.get("checkpoint_every_optimizer_steps", 100))
  if checkpoint_interval < 1:
    raise ValueError("checkpoint_every_optimizer_steps must be positive")
  warmup = max(1, round(total_steps * float(settings.get("warmup_fraction", 0.05))))

  def schedule(step):
    if step < warmup:
      return (step + 1) / warmup
    return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

  scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
  if phase3d:
    from src.phase3d.losses import Phase3DLoss

    loss_fn = Phase3DLoss(
      blank_id,
      articulatory_weight=float(settings.get("articulatory_weight", 0.1)),
      boundary_weight=float(settings.get("boundary_weight", 0.05)),
      acoustic_weight=float(settings.get("acoustic_weight", 0.02)),
      acoustic_boundary_weight=float(settings.get("acoustic_boundary_weight", 0.02)),
      boundary_positive_weight=float(settings.get("boundary_positive_weight", 1.0)),
      boundary_focal_gamma=settings.get("boundary_focal_gamma"),
      huber_delta=float(settings.get("acoustic_huber_delta", 1.0)),
      acoustic_groups=getattr(model, "acoustic_schema", {}),
      acoustic_group_weights=settings.get("acoustic_group_weights"),
      acoustic_absolute_reliability=settings.get("acoustic_absolute_reliability", False),
    )
  else:
    loss_fn = MultitaskLoss(
      blank_id,
      articulatory_weight=float(settings.get("articulatory_weight", 0.1)),
      boundary_weight=float(settings.get("boundary_weight", 0.05)),
      boundary_positive_weight=float(settings.get("boundary_positive_weight", 1.0)),
      boundary_focal_gamma=settings.get("boundary_focal_gamma"),
      posterior_weight=settings.get("posterior_weight", 0.0),
      posterior_temperature=settings.get("posterior_temperature", 1.0),
    )
  start_epoch = 0
  best_per = math.inf
  best_epoch = -1
  history = []
  initial_validation = None
  pending_epoch = None
  latest = checkpoints / "latest.pt"
  identity = sha256_json(
    {
      "settings": settings,
      "architecture": model.checkpoint_metadata(),
      "training": admitted,
      "selection": validation_dataset.records,
      "cache": train_dataset.cache.fingerprint,
      "vocabulary": list(vocabulary),
      "blank_id": blank_id,
      "device": str(device),
    }
  )
  if resume and latest.is_file():
    state = torch.load(latest, map_location="cpu", weights_only=False)
    if state.get("identity") != identity or "sampler" not in state:
      raise ValueError(
        "Training checkpoint identity changed. Use a new output directory."
      )
    if state["sampler"]["seed"] != sampler.seed:
      raise ValueError("Training checkpoint sampler seed changed")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    _restore_rng(state["rng"])
    start_epoch = state["sampler"]["epoch"]
    pending_epoch = state["epoch_progress"]
    best_per = state["best_per"]
    best_epoch = state["best_epoch"]
    history = state["history"]
    initial_validation = state["initial_validation"]
  patience = int(settings.get("patience", 3))
  min_updates = (
    total_steps
    if settings.get("match_full_update_budget")
    else int(settings.get("min_optimizer_updates", 0))
  )
  if min_updates < 0 or min_updates > total_steps:
    raise ValueError("min_optimizer_updates must fit the planned optimization budget")

  def checkpoint_payload(epoch, next_batch, epoch_progress=None):
    return {
      "model": model.state_dict(),
      "optimizer": optimizer.state_dict(),
      "scheduler": scheduler.state_dict(),
      "rng": _rng_state(device),
      "sampler": {"seed": sampler.seed, "epoch": epoch, "next_batch": next_batch},
      "epoch_progress": epoch_progress,
      "epoch": epoch if epoch_progress is not None else epoch - 1,
      "best_per": best_per,
      "best_epoch": best_epoch,
      "history": history,
      "initial_validation": initial_validation,
      "metadata": model.checkpoint_metadata(),
      "vocabulary": list(vocabulary),
      "blank_id": blank_id,
      "seed": seed,
      "identity": identity,
    }

  def score():
    validation = evaluate_model(
      model,
      validation_dataset,
      vocabulary,
      blank_id,
      device=device,
      measure_latency=True,
      score_ctc_loss=bool(settings.get("diagnostic")),
    )
    summary = validation["summary"]
    rate_deltas = {}
    eligible = True
    for name in ("insertion", "deletion"):
      rate = f"{name}_rate"
      limit = settings.get(f"max_{name}_increase_pp")
      if validation_baseline is not None:
        rate_deltas[rate] = (
          summary["micro"][rate] - validation_baseline["summary"]["micro"][rate]
        )
      if limit is not None and not settings.get("diagnostic"):
        if rate not in rate_deltas:
          raise ValueError("Checkpoint rate constraints require a selection baseline")
        eligible &= rate_deltas[rate] <= limit
    return {
      "validation_micro_per": summary["micro"]["per"],
      "validation_metrics": summary,
      "validation_cohorts": validation["per_cohort"],
      "validation_language_deltas_vs_B0": language_deltas(
        validation, validation_baseline, training_counts
      )
      if validation_baseline is not None
      else None,
      "validation_rate_deltas_pp_vs_B0": rate_deltas,
      "selection_eligible": eligible,
      "selection_cached_inference_seconds_per_example": validation[
        "cached_inference_seconds_per_example"
      ],
      "blank_posterior_mass": validation["blank_posterior_mass"],
      "empty_prediction_rate": validation["empty_prediction_rate"],
      "deletion_rate": summary["micro"]["deletion_rate"],
      "scoring_partition": "training_fit_only"
      if settings.get("diagnostic")
      else "selection",
      "training_fit_ctc_loss": validation["ctc_loss_per_target_phone"],
    }

  started = perf_counter()
  if initial_validation is None:
    initial_validation = {
      **score(),
      "epoch": 0,
      "optimizer_steps": 0,
      "optimizer_updates_completed": 0,
      "learning_rate": optimizer.param_groups[0]["lr"],
    }
    if initial_validation["selection_eligible"]:
      best_per, best_epoch = initial_validation["validation_micro_per"], 0
    payload = checkpoint_payload(0, 0)
    save_checkpoint(checkpoints / "initial.pt", payload)
    if best_epoch == 0:
      save_checkpoint(checkpoints / "best.pt", payload)
    save_checkpoint(latest, payload)
    atomic_write_text(
      root / "training_metrics.jsonl",
      json.dumps(initial_validation, sort_keys=True) + "\n",
    )

  for epoch in range(start_epoch, epochs):
    if (
      best_epoch >= 0
      and epoch - best_epoch >= patience
      and scheduler.last_epoch >= min_updates
    ):
      break
    model.train()
    optimizer.zero_grad(set_to_none=True)
    sum_names = [
      "total",
      "supervised",
      "ctc",
      "articulatory",
      "boundary",
      "posterior_kl",
      "weighted_posterior_kl",
    ]
    if phase3d:
      sum_names.extend(
        (
          "acoustic",
          "acoustic_boundary",
          "weighted_acoustic",
          "weighted_acoustic_boundary",
        )
      )
    sums = dict.fromkeys(sum_names, 0.0)
    target_accounting = Counter()
    batches = steps = frames = 0
    task_gradient_norms = {}
    task_gradient_samples = []
    gradient_norm = None
    sampled_languages = Counter()
    sampled_cohorts = Counter()
    blank_mass = lr_sum = gradient_norm_sum = 0.0
    lr_min = lr_max = None
    if pending_epoch is not None:
      sums = pending_epoch["sums"]
      target_accounting.update(pending_epoch.get("target_accounting", {}))
      batches, steps, frames = (
        pending_epoch[key] for key in ("batches", "steps", "frames")
      )
      task_gradient_norms = pending_epoch["task_gradient_norms"]
      task_gradient_samples = pending_epoch.get("task_gradient_samples", [])
      gradient_norm = pending_epoch["gradient_norm"]
      sampled_languages.update(pending_epoch["sampled_languages"])
      sampled_cohorts.update(pending_epoch["sampled_cohorts"])
      blank_mass = pending_epoch["blank_mass"]
      lr_sum, lr_min, lr_max = (
        pending_epoch[key] for key in ("lr_sum", "lr_min", "lr_max")
      )
      gradient_norm_sum = pending_epoch["gradient_norm_sum"]
      if batches != state["sampler"]["next_batch"]:
        raise ValueError("Training checkpoint sampler cursor is inconsistent")
      pending_epoch = None
    sampler.set_epoch(epoch, batches)
    loader_rng.manual_seed(seed + epoch)
    num_batches = epoch_batches[epoch]
    for batch_number, batch in enumerate(loader, start=batches):
      batch = _to_device(batch, device)
      sampled_languages.update(row["language"] for row in batch["records"])
      sampled_cohorts.update(row["cohort"] for row in batch["records"])
      if any(value.requires_grad for value in batch["representations"].values()):
        raise RuntimeError("Cached representations must be detached")
      output_values = forward_batch(model, batch)
      with torch.no_grad():
        blank_mass += float(
          output_values["ipa_logits"][batch["mask"]]
          .float()
          .softmax(-1)[:, blank_id]
          .sum()
        )
      losses = loss_fn(output_values, batch)
      if not torch.isfinite(losses["total"]):
        raise RuntimeError("Phase 3B loss became non-finite")
      adaptive_sample = None
      gradient_correction = []
      gradient_control = settings.get("phase9_gradient_control")
      if gradient_control:
        if not phase3d or settings.get("adaptive_loss_weighting", False):
          raise ValueError("Phase 9 gradient control requires an exclusive Phase 3D objective")
        from src.phase3d.gradient_control import prepare

        losses, adaptive_sample, gradient_correction, gradient_accounting = prepare(
          model, losses, loss_fn.weights, mode=gradient_control,
          ratio=float(settings.get("phase9_gradient_ratio", 0.25)),
          batch_index=batch_number, optimizer_updates=scheduler.last_epoch, seed=seed,
        )
        target_accounting.update(gradient_accounting)
      elif phase3d and settings.get("adaptive_loss_weighting", False):
        from src.phase3d.adaptive import adapt

        losses, adaptive_sample = adapt(
          model, losses, loss_fn.weights,
          batch_index=batch_number, optimizer_updates=scheduler.last_epoch,
        )
      if (
        shared_diagnostics
        and batch_number % diagnostic_interval == 0
        and len(task_gradient_samples) < diagnostic_limit
      ):
        sample = adaptive_sample if adaptive_sample is not None else measure(
          model,
          losses,
          loss_fn.weights,
          batch_index=batch_number,
          optimizer_updates=scheduler.last_epoch,
        )
        task_gradient_samples.append(sample)
        # Keep the legacy field as a first-sample view; the new report includes
        # explicit scope, support, all sampled batches and aggregate statistics.
        if len(task_gradient_samples) == 1:
          task_gradient_norms = {
            task: entry["weighted_norm"]
            for task, entry in sample["tasks"].items()
          }
      elif (
        not phase3d
        and settings.get("gradient_diagnostics", False)
        and not task_gradient_norms
      ):
        parameters = [value for value in model.parameters() if value.requires_grad]
        diagnostic_losses = [
          ("ctc", losses["ctc"]),
          ("articulatory", losses["weighted_articulatory"]),
          ("boundary", losses["weighted_boundary"]),
        ]
        for task, value in diagnostic_losses:
          gradients = torch.autograd.grad(
            value,
            parameters,
            retain_graph=True,
            allow_unused=True,
          )
          squares = [
            gradient.detach().square().sum()
            for gradient in gradients
            if gradient is not None
          ]
          task_gradient_norms[task] = (
            float(torch.sqrt(torch.stack(squares).sum())) if squares else 0.0
          )
      group_size = min(
        accumulation, num_batches - (batch_number // accumulation) * accumulation
      )
      (losses["total"] / group_size).backward()
      if gradient_correction:
        from src.phase3d.gradient_control import apply_correction

        apply_correction(gradient_correction, group_size)
      do_step = (
        batch_number + 1
      ) % accumulation == 0 or batch_number + 1 == num_batches
      if do_step:
        lr = optimizer.param_groups[0]["lr"]
        lr_sum += lr
        lr_min = lr if lr_min is None else min(lr_min, lr)
        lr_max = lr if lr_max is None else max(lr_max, lr)
        gradient_norm = float(
          torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(settings.get("gradient_clip_norm", 1.0))
          )
        )
        gradient_norm_sum += gradient_norm
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        steps += 1
      for name in sums:
        sums[name] += float(losses[name].detach())
      for name in (
        "ctc_targets",
        "ctc_examples",
        "articulatory_targets",
        "boundary_targets",
        "acoustic_targets",
        "acoustic_reliability_support",
        "acoustic_boundary_targets",
        "acoustic_boundary_reliability_support",
      ):
        if name in losses:
          target_accounting[name] += float(losses[name])
      frames += int(batch["input_lengths"].sum())
      batches += 1
      if do_step and (
        scheduler.last_epoch % checkpoint_interval == 0 or batches == num_batches
      ):
        save_checkpoint(
          latest,
          checkpoint_payload(
            epoch,
            batches,
            {
              "sums": sums,
              "target_accounting": dict(target_accounting),
              "batches": batches,
              "steps": steps,
              "frames": frames,
              "task_gradient_norms": task_gradient_norms,
              **({"task_gradient_samples": task_gradient_samples} if shared_diagnostics else {}),
              "gradient_norm": gradient_norm,
              "sampled_languages": dict(sampled_languages),
              "sampled_cohorts": dict(sampled_cohorts),
              "blank_mass": blank_mass,
              "lr_sum": lr_sum,
              "lr_min": lr_min,
              "lr_max": lr_max,
              "gradient_norm_sum": gradient_norm_sum,
            },
          ),
        )
    if batches != num_batches or steps != math.ceil(num_batches / accumulation):
      raise RuntimeError("Optimizer steps diverged from the per-epoch schedule")
    row = {
      **score(),
      "epoch": epoch + 1,
      "training": {name: value / max(1, batches) for name, value in sums.items()},
      "trainable_parameters": model.trainable_parameters,
      "sampled_languages": dict(sampled_languages),
      "sampled_cohorts": dict(sampled_cohorts),
      "training_blank_posterior_mass": blank_mass / frames,
      "learning_rate": optimizer.param_groups[0]["lr"],
      "learning_rates_applied": {"min": lr_min, "max": lr_max, "mean": lr_sum / steps},
      "gradient_norm": gradient_norm,
      "mean_gradient_norm": gradient_norm_sum / steps,
      "task_gradient_norms": task_gradient_norms,
      **({"task_gradient_diagnostics": summarize(task_gradient_samples)} if shared_diagnostics else {}),
      "target_accounting": dict(target_accounting),
      "batches": batches,
      "optimizer_steps": steps,
      "optimizer_updates_completed": scheduler.last_epoch,
      "valid_frames": frames,
    }
    history.append(row)
    per = row["validation_micro_per"]
    improved = row["selection_eligible"] and per < best_per
    if improved:
      best_per, best_epoch = per, epoch + 1
    payload = checkpoint_payload(epoch + 1, 0)
    if improved:
      save_checkpoint(checkpoints / "best.pt", payload)
    save_checkpoint(latest, payload)
    atomic_write_text(
      root / "training_metrics.jsonl",
      "".join(
        json.dumps(item, sort_keys=True) + "\n"
        for item in [initial_validation, *history]
      ),
    )
    if (
      best_epoch >= 0
      and epoch + 1 - best_epoch >= patience
      and scheduler.last_epoch >= min_updates
    ):
      break
  if best_epoch >= 0:
    load_checkpoint(checkpoints / "best.pt", model, device=device)
  return {
    "epochs_completed": len(history),
    "best_epoch": best_epoch,
    "best_validation_micro_per": best_per if best_epoch >= 0 else None,
    "status": "trained" if best_epoch >= 0 else "no_eligible_checkpoint",
    "sampling": sampling,
    "admitted_training_examples_by_language": dict(training_counts),
    "admitted_training_examples_by_cohort": dict(cohort_counts),
    "trainable_parameters": model.trainable_parameters,
    "seconds": perf_counter() - started,
    "rejected_ctc_targets": rejected,
    "checkpoint": str((checkpoints / "best.pt").resolve()) if best_epoch >= 0 else None,
    "history": history,
    "initial_validation": initial_validation,
    "planned_optimizer_steps": total_steps,
    "optimizer_steps": scheduler.last_epoch,
    "planned_batches_per_epoch": epoch_batches,
  }
