"""Dataset integration for training-only acoustic supervision."""

from __future__ import annotations

import numpy as np

from src.phase3b.data import CachedSequenceDataset
from src.phase3b.data import collate_sequences as _base_collate
from src.phase3c.normalization import transform

from .targets import combine_boundary_targets, shuffled_acoustic_targets


class AcousticSupervisionDataset(CachedSequenceDataset):
  def __init__(
    self,
    source,
    acoustic_reader,
    spec,
    stats,
    teacher,
    *,
    seed=0,
    minimum_boundary_reliability=0.25,
    reliability_mode="raw",
    reliability_map=None,
  ):
    super().__init__(
      source.records,
      source.cache,
      source.vocabulary,
      source.blank_id,
      source.teacher,
      source.residual,
    )
    self.reader = acoustic_reader
    self.spec = spec.to_dict() if hasattr(spec, "to_dict") else dict(spec)
    self.stats = stats
    self.boundary_teacher = teacher
    self.seed = int(seed)
    self.minimum_boundary_reliability = float(minimum_boundary_reliability)
    self.reliability_mode = reliability_mode
    self.reliability_map = reliability_map
    if reliability_mode.startswith("feature_") and reliability_map is None:
      raise ValueError("Calibrated supervision requires a frozen feature map")

  def __getitem__(self, index):
    item = super().__getitem__(index)
    record = item["record"]
    needs_acoustic = bool(self.spec["groups"]) or self.spec["boundary_supervision"] in {
      "acoustic",
      "combined",
    }
    if not needs_acoustic:
      return item
    raw, aligned = self.reader(record)
    offset = record.get("native_crop", (0, 0))[0] / record["source_sample_rate"]
    if not np.allclose(aligned.times, item["timestamps"] + offset, atol=1e-8, rtol=0):
      raise ValueError("Acoustic and neural frame alignment differs")
    if not np.array_equal(aligned.frame_valid, item["valid_mask"]):
      raise ValueError("Acoustic and neural validity masks differ")
    values = transform(
      aligned,
      self.spec.get("normalization", "standard"),
      self.stats,
      speaker=record.get("speaker_id") if record.get("speaker_reliable") else None,
    )
    valid = aligned.valid.copy()
    reliability = aligned.reliability.copy()
    if self.reliability_mode.startswith("feature_"):
      reliability = self.reliability_map.apply(
        reliability, valid, aligned.names, self.reliability_mode
      )
    if self.spec.get("shuffle"):
      values, valid, reliability = shuffled_acoustic_targets(
        values,
        valid,
        reliability,
        seed=self.seed,
        utterance_id=item["utt_id"],
      )
    item["targets"].update(
      acoustic_targets=values.astype(np.float32),
      acoustic_valid=valid,
      acoustic_reliability=reliability.astype(np.float32),
    )
    mode = self.spec["boundary_supervision"]
    if mode != "none":
      if mode in {"acoustic", "combined"}:
        high_resolution = self.boundary_teacher.generate(raw)
        pseudo, pseudo_reliability = self.boundary_teacher.align(
          high_resolution, aligned.times, aligned.frame_valid
        )
      else:
        pseudo = np.full(len(aligned.times), np.nan, np.float32)
        pseudo_reliability = np.zeros(len(aligned.times), np.float32)
      composed = combine_boundary_targets(
        item["targets"].get(
          "boundary", np.full(len(aligned.times), np.nan, np.float32)
        ),
        pseudo,
        pseudo_reliability,
        mode=mode,
        minimum_reliability=self.minimum_boundary_reliability,
        frame_valid=item["valid_mask"],
      )
      item["targets"].update(composed)
    return item


def collate_sequences(items, *, inference=False):
  """Keep auxiliary-only examples while preserving explicit CTC eligibility."""
  # Phase 3D always retains rejected CTC examples so valid auxiliary targets can
  # contribute; ``ctc_eligible`` below prevents fabricated recognition targets.
  result = _base_collate(items, inference=True)
  if result.get("empty"):
    return result
  result["ctc_eligible"] = np.array(
    [item["ctc_rejection"] is None for item in items], dtype=bool
  )
  import torch

  result["ctc_eligible"] = torch.from_numpy(result["ctc_eligible"])
  return result
