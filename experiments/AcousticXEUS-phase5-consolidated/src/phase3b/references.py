"""Exact Phase 3A decoder artifacts and compatible frame-level teachers."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.artifacts import sha256_json
from src.config import file_sha256
from src.phase3.calibration import calibrate_heads
from src.phase3.experiments import Experiment, named_experiments
from src.phase3.fusion import fuse_logits

REFERENCE_IDS = ("A0", "A4-12", "A5", "A7", "A10")


def reference_artifacts(settings, *, synthetic=False, directory=None):
  paths = {}
  matrix = {}
  directory = directory or os.environ.get("PHASE3A_ARTIFACT_DIR")
  base = (
    Path(os.path.expandvars(directory)).expanduser()
    if directory
    else Path("experiments/phase3-published/full")
  )
  if directory and not base.is_dir():
    raise ValueError(f"Phase 3A artifact directory is missing: {base}")
  for key, filename in (
    ("calibration_artifact", "calibrate.json"),
    ("static_fusion_artifact", "static_fusion.json"),
    ("selection_artifact", "select.json"),
  ):
    configured = settings.get(key)
    path = (
      Path(os.path.expandvars(configured)).expanduser()
      if configured
      else base / filename
    )
    if not path.is_file():
      if configured or (directory and key == "selection_artifact"):
        raise ValueError(f"Phase 3A artifact is missing: {path}")
      continue
    artifact = json.loads(path.read_text())
    winner = artifact.get("selected", {})
    if "experiment" in winner:
      matrix[winner["experiment"]["experiment_id"]] = winner
    else:
      matrix.update(winner)
    matrix.update(artifact.get("matrix", {}))
    paths[key] = {"path": str(path.resolve()), "sha256": file_sha256(path)}
  defaults = named_experiments()
  for name in ("A0", "A4-12"):
    matrix.setdefault(name, {"experiment": asdict(defaults[name])})
  if synthetic and not paths:
    matrix = {name: {"experiment": asdict(defaults[name])} for name in REFERENCE_IDS}
  controls = {}
  for name in REFERENCE_IDS:
    if name in matrix:
      item = matrix[name]
      value = item["experiment"]
      experiment = Experiment.from_dict(value)
      if experiment.experiment_id != name:
        raise ValueError(f"Phase 3A artifact has the wrong experiment for {name}")
      controls[name] = (experiment, item.get("gate"))
  return controls, paths


def original_logits(targets):
  return {
    head: targets[key]
    for head, key in (
      ("final", "original_final_logits"),
      ("12", "original_layer12_logits"),
      ("4", "original_4_logits"),
      ("8", "original_8_logits"),
    )
    if key in targets
  }


def teacher_for(settings, vocabulary, blank_id, references):
  source = settings.get("source", "final")
  if source not in {"final", "A7", "external"}:
    raise ValueError("Teacher source must be final, A7, or external frame posteriors")
  experiment = None
  directory = None
  if source == "A7":
    if "A7" not in references:
      raise ValueError("The A7 teacher requires the original Phase 3A A7 artifact")
    experiment, _gate = references["A7"]
    if experiment.adaptive is not None or experiment.decoder != "greedy":
      raise ValueError("A7 teacher requires calibrated static frame-level fusion")
  elif source == "external":
    directory = Path(os.path.expandvars(settings["directory"])).expanduser()
  return FrameTeacher(source, tuple(vocabulary), blank_id, experiment, directory)


def fused_frame_log_probabilities(logits, mask, experiment, blank_id):
  """Use the Phase 3A log-domain calculation and retain its argmax precision."""
  values = np.zeros_like(logits[experiment.heads[0]], dtype=np.float64)
  if mask.any():
    calibrated = calibrate_heads(
      {name: logits[name][mask] for name in experiment.heads},
      blank_id,
      global_calibration=experiment.calibration,
      per_head=experiment.head_calibration,
    )
    values[mask] = fuse_logits(
      calibrated,
      heads=experiment.heads,
      weights=experiment.weights,
      method=experiment.fusion,
    )
  return values


@dataclass(frozen=True)
class FrameTeacher:
  source: str
  vocabulary: tuple[str, ...]
  blank_id: int
  experiment: Experiment | None
  directory: Path | None

  def __call__(self, item):
    mask = item["valid_mask"]
    shape = (len(mask), len(self.vocabulary))
    logits = original_logits(item["targets"])
    if self.source == "final":
      return logits["final"]
    if self.experiment is not None:
      return fused_frame_log_probabilities(logits, mask, self.experiment, self.blank_id)
    with np.load(
      self.directory / f"{sha256_json(item['utt_id'])}.npz", allow_pickle=False
    ) as archive:
      probabilities = archive["probabilities"]
      if (
        tuple(archive["vocabulary"].tolist()) != self.vocabulary
        or int(archive["blank_id"]) != self.blank_id
        or str(archive["utt_id"]) != item["utt_id"]
        or not np.array_equal(archive["timestamps"], item["timestamps"])
        or not np.array_equal(archive["valid_mask"], mask)
        or probabilities.shape != shape
        or not np.isfinite(probabilities[mask]).all()
        or (probabilities[mask] < 0).any()
        or not np.allclose(probabilities[mask].sum(axis=-1), 1, atol=1e-5)
      ):
        raise ValueError(f"Incompatible external teacher for {item['utt_id']}")
    values = np.zeros(shape, dtype=np.float32)
    with np.errstate(divide="ignore"):
      values[mask] = np.log(probabilities[mask])
    return values
