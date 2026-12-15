"""Bounded-memory cache dataset and variable-length collation."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from src.phase3.training import ctc_target


class CachedSequenceDataset(Dataset):
  def __init__(
    self, records: list[dict], cache, vocabulary, blank_id, teacher=None, residual=None
  ):
    self.records = records
    self.cache = cache
    self.vocabulary = tuple(vocabulary)
    self.blank_id = int(blank_id)
    self.teacher = teacher
    self.residual = residual

  def __len__(self):
    return len(self.records)

  def __getitem__(self, index):
    record = self.records[index]
    item = self.cache.read(record["utt_id"])
    if self.teacher is not None:
      item["targets"]["teacher_log_probs"] = self.teacher(item)
    if self.residual is not None:
      item["targets"]["residual_base_logits"] = self.residual(item)
    frames = int(item["valid_mask"].sum())
    targets, reason = ctc_target(
      record["reference"], self.vocabulary, self.blank_id, frames
    )
    return {
      **item,
      "record": record,
      "ctc_target": targets,
      "ctc_rejection": reason,
    }


class FrameBudgetBatchSampler(Sampler[list[int]]):
  def __init__(
    self,
    lengths: list[int],
    frame_budget: int,
    *,
    shuffle: bool = False,
    seed: int = 0,
    weights: list[float] | None = None,
    cohorts: list[str] | None = None,
    known_spans_per_full: float | None = None,
  ):
    if not lengths or min(lengths) < 0 or frame_budget < 1:
      raise ValueError("Need nonnegative lengths and a positive frame budget")
    self.lengths = lengths
    self.frame_budget = frame_budget
    self.shuffle = shuffle
    self.seed = seed
    self.epoch = 0
    self.start_batch = 0
    self.weights = weights
    self.cohorts = cohorts
    self.known_spans_per_full = known_spans_per_full
    if known_spans_per_full is not None and (
      not np.isfinite(known_spans_per_full) or known_spans_per_full <= 0
    ):
      raise ValueError("known_spans_per_full must be finite and positive")

  def set_epoch(self, epoch: int, start_batch: int = 0):
    self.epoch = epoch
    self.start_batch = start_batch

  def batches_for(self, epoch: int) -> list[list[int]]:
    indices = list(range(len(self.lengths)))
    rng = np.random.default_rng(self.seed + epoch)
    if self.shuffle:
      if self.known_spans_per_full is not None:
        full = [i for i in indices if self.cohorts[i] == "full_utterance"]
        spans = [i for i in indices if self.cohorts[i] == "known_span"]
        if not full or not spans:
          raise ValueError("Cohort ratio requires both full utterances and known spans")

        def draw(pool, count, *, rotate=False):
          if self.weights is not None:
            weights = np.asarray(self.weights)[pool]
            return rng.choice(pool, size=count, p=weights / weights.sum()).tolist()
          if rotate:
            draws = []
            offset = epoch * count
            while len(draws) < count:
              cycle, start = divmod(offset, len(pool))
              cycle_rng = np.random.default_rng([self.seed, cycle])
              part = cycle_rng.permutation(pool)[start : start + count - len(draws)]
              draws.extend(part.tolist())
              offset += len(part)
            return draws
          complete, remainder = divmod(count, len(pool))
          return [int(i) for _ in range(complete) for i in rng.permutation(pool)] + (
            rng.permutation(pool)[:remainder].tolist() if remainder else []
          )

        count = max(1, round(len(full) * self.known_spans_per_full))
        indices = draw(full, len(full)) + draw(spans, count, rotate=True)
        rng.shuffle(indices)
      elif self.weights is None:
        rng.shuffle(indices)
      else:
        indices = rng.choice(indices, size=len(indices), p=self.weights).tolist()
    indices.sort(key=lambda index: self.lengths[index], reverse=True)
    batches: list[list[int]] = []
    for index in indices:
      # A long clip gets its own batch and is never cropped or excluded.
      if (
        not batches
        or self.lengths[batches[-1][0]] * (len(batches[-1]) + 1) > self.frame_budget
      ):
        batches.append([index])
      else:
        batches[-1].append(index)
    if self.shuffle:
      rng.shuffle(batches)
    return batches

  def __iter__(self) -> Iterator[list[int]]:
    yield from self.batches_for(self.epoch)[self.start_batch :]

  def __len__(self):
    return len(self.batches_for(self.epoch)) - self.start_batch


def collate_sequences(items: list[dict], *, inference=False) -> dict:
  if not items:
    raise ValueError("Cannot collate an empty batch")
  usable = (
    items if inference else [item for item in items if item["ctc_rejection"] is None]
  )
  rejected = [item for item in items if item["ctc_rejection"] is not None]
  if not usable:
    return {"empty": True, "rejected": rejected}
  layers = tuple(usable[0]["representations"])
  if any(tuple(item["representations"]) != layers for item in usable):
    raise ValueError("Cached examples have incompatible representation layers")
  frames = max(len(item["valid_mask"]) for item in usable)
  mask = torch.zeros((len(usable), frames), dtype=torch.bool)
  timestamps = torch.full((len(usable), frames), float("nan"), dtype=torch.float64)
  representations = {}
  for name in layers:
    dimension = usable[0]["representations"][name].shape[1]
    representations[name] = torch.zeros(
      (len(usable), frames, dimension), dtype=torch.float32
    )
  target_names = sorted(
    {
      name
      for item in usable
      for name in item["targets"]
      if name.startswith("boundary") or name.startswith("articulatory__")
    }
  )
  frame_targets = {}
  for name in (
    "original_final_logits",
    "teacher_log_probs",
    "residual_base_logits",
    "acoustic_values",
    "acoustic_valid",
    "acoustic_reliability",
    "acoustic_targets",
  ):
    if name in usable[0]["targets"]:
      width = usable[0]["targets"][name].shape[1]
      dtype = (
        torch.float64
        if name == "residual_base_logits"
        else torch.bool
        if name == "acoustic_valid"
        else torch.float32
      )
      frame_targets[name] = torch.zeros((len(usable), frames, width), dtype=dtype)
  for name in ("acoustic_boundary", "acoustic_boundary_reliability"):
    if name in usable[0]["targets"]:
      fill = float("nan") if name == "acoustic_boundary" else 0.0
      frame_targets[name] = torch.full((len(usable), frames), fill, dtype=torch.float32)
  for name in target_names:
    dtype = torch.float32 if name.startswith("boundary") else torch.long
    fill = float("nan") if dtype == torch.float32 else -100
    frame_targets[name] = torch.full((len(usable), frames), fill, dtype=dtype)
  ctc = []
  ctc_lengths = []
  for row, item in enumerate(usable):
    count = len(item["valid_mask"])
    mask[row, :count] = torch.from_numpy(item["valid_mask"])
    timestamps[row, :count] = torch.from_numpy(item["timestamps"])
    for name in layers:
      representations[name][row, :count] = torch.from_numpy(
        item["representations"][name].astype(np.float32)
      )
    for name, target in item["targets"].items():
      if name in frame_targets:
        frame_targets[name][row, :count] = torch.from_numpy(target)
    # CTC lengths require dense valid frames. Compact the same mask across
    # representations, timestamps, base logits, and auxiliary targets.
    keep = mask[row, :count].clone()
    valid_count = int(keep.sum())
    if valid_count != count:
      for values in (*representations.values(), *frame_targets.values(), timestamps):
        values[row, :valid_count] = values[row, :count][keep]
      mask[row, :count] = torch.arange(count) < valid_count
    tokens = item["ctc_target"] or []
    ctc.extend(tokens)
    ctc_lengths.append(len(tokens))
  return {
    "empty": False,
    "representations": representations,
    "mask": mask,
    "timestamps": timestamps,
    "targets": torch.tensor(ctc, dtype=torch.long),
    "target_lengths": torch.tensor(ctc_lengths, dtype=torch.long),
    "input_lengths": mask.sum(1).to(torch.long),
    "frame_targets": frame_targets,
    "records": [item["record"] for item in usable],
    "rejected": rejected,
  }


def forward_batch(model, batch):
  features = batch["frame_targets"]
  options = {}
  if "acoustic_values" in features:
    options["acoustic"] = tuple(
      features[f"acoustic_{name}"] for name in ("values", "valid", "reliability")
    )
  return model(
    batch["representations"],
    batch["mask"],
    timestamps=dict.fromkeys(batch["representations"], batch["timestamps"]),
    pretrained_logits=batch["frame_targets"].get(
      "residual_base_logits", batch["frame_targets"].get("original_final_logits")
    ),
    **options,
  )
