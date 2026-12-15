"""Profile a trusted, completed Phase 3D run and write separate reports."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from src.artifacts import atomic_write_json, sha256_json
from src.config import file_sha256
from src.phase3b.cache import RepresentationCache
from src.phase3b.experiments import ExperimentSpec
from src.phase3b.workflow import Workflow as Phase3BWorkflow
from src.phase3b.workflow import _json
from src.phase3c.acoustic import Config, feature_groups

from . import reporting
from .experiments import select
from .workflow import Workflow


def _historical_receipts(root):
  state = _json(root / "workflow_state.json")
  receipts = {}

  def verify(stage):
    if stage in receipts:
      return
    for dependency in Workflow.stages[stage]:
      verify(dependency)
    path = root / f"{stage}.json"
    receipt = state.get(stage, {})
    if (
      not receipt.get("fingerprint")
      or not path.is_file()
      or receipt.get("sha256") != file_sha256(path)
    ):
      raise ValueError(
        f"Historical {stage} receipt is missing or fails checksum verification"
      )
    receipts[stage] = receipt

  verify("evaluate")
  for stage, alias in (("select", "selection"), ("calibrate", "calibration")):
    path = root / f"{alias}.json"
    if not path.is_file() or file_sha256(path) != receipts[stage]["sha256"]:
      raise ValueError(f"Historical {alias} alias does not match its receipt")
  return receipts


class PostTrainingWorkflow(Workflow):
  def __init__(self, args, root):
    preflight = _json(root / "preflight.json")
    if file_sha256(Path(args.config)) != preflight["config_sha256"]:
      raise ValueError(
        "Use the original Phase 3D configuration recorded in preflight.json"
      )
    Phase3BWorkflow.__init__(
      self,
      SimpleNamespace(
        config=args.config,
        mode=args.mode,
        output=root,
        device=args.device,
        synthetic=preflight["synthetic"],
        experiment=None,
        recipe=None,
        phase3a_artifact_dir=args.phase3a_artifact_dir,
      ),
    )
    if self.synthetic != preflight["synthetic"]:
      raise ValueError("The selected mode conflicts with the historical synthetic flag")
    training = _json(root / "train.json")["experiments"]
    selection = _json(root / "select.json")["experiments"]
    evaluation = _json(root / "evaluate.json")["primary_greedy_results"]
    calibration = _json(root / "calibrate.json")["experiments"]
    trained = set(self._trained())
    if (
      not trained or trained != set(calibration) or trained != set(evaluation) - {"B0"}
    ):
      raise ValueError(
        "Selection, calibration, and evaluation disagree on trained models"
      )
    self.selected = {}
    for name in sorted(trained):
      row = training.get(name, {})
      if row.get("status") != "trained" or any(
        row.get(field) != selection[name].get(field)
        for field in ("checkpoint", "best_epoch")
      ):
        raise ValueError(f"Training and selection disagree for {name}")
      original = Path(row["checkpoint"])
      expected = (name, "checkpoints", "best.pt")
      checkpoint = root.joinpath(*expected)
      if original.parts[-3:] != expected or checkpoint.resolve() != checkpoint:
        raise ValueError(
          f"Selected checkpoint for {name} must be a file within the run"
        )
      experiment = row["experiment"]
      if experiment["experiment_id"] != name:
        raise ValueError(f"Training experiment ID differs for {name}")
      self.selected[name] = ExperimentSpec(
        **{**experiment, "representations": tuple(experiment["representations"])}
      )
    specs = select(self.selected, self.config.get("experiments", {}))
    self.matrix = {name: spec.to_dict() for name, spec in specs.items()}
    self.groups = feature_groups(Config(**self.config.get("acoustic", {})))
    extraction = _json(root / "extract.json")
    cache_run = args.neural_run or extraction.get("neural_cache_reused") or root
    self.neural_cache_root = Path(cache_run).resolve() / "representations"
    self.selection = selection
    self.training = training
    self.checkpoint_hashes = {}

  def _disk_cache(self, codec):
    return RepresentationCache(
      self.neural_cache_root,
      identity=codec["identity"],
      dtype=codec["dtype"],
      read_only=True,
    )

  def _checkpoint_path(self, name):
    return self.root / name / "checkpoints" / "best.pt"

  def _load_model(self, name):
    path = self._checkpoint_path(name)
    digest = file_sha256(path)
    if self.checkpoint_hashes.setdefault(name, digest) != digest:
      raise ValueError(f"Selected checkpoint changed during profiling for {name}")
    # Historical training checkpoints contain NumPy RNG state. Use trusted local runs.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = self._model(name)
    codec = self._codec()
    history = self.training[name]
    best_epoch = self.selection[name]["best_epoch"]
    if (
      checkpoint.get("metadata") != model.checkpoint_metadata()
      or checkpoint.get("vocabulary") != codec["vocabulary"]
      or checkpoint.get("blank_id") != codec["blank_id"]
      or checkpoint.get("best_epoch") != best_epoch
      or checkpoint.get("best_per") != self.selection[name]["validation_micro_per"]
      or sha256_json(checkpoint.get("history"))
      != sha256_json(history["history"][:best_epoch])
      or sha256_json(checkpoint.get("initial_validation"))
      != sha256_json(history["initial_validation"])
      or model.trainable_parameters != history["trainable_parameters"]
      or not checkpoint.get("identity")
    ):
      raise ValueError(
        f"Selected checkpoint metadata disagrees with run artifacts for {name}"
      )
    model.load_state_dict(checkpoint["model"], strict=True)
    return model


def run(args):
  root, output = Path(args.run).resolve(), Path(args.output).resolve()
  if output == root or root in output.parents or output.exists():
    raise ValueError("Use a new report directory outside the historical run")
  # A shared lock prevents a running workflow from changing inputs during the read.
  # Opening the existing lock read-only does not create or update source artifacts.
  with (root / ".workflow.lock").open("rb") as lock:
    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    receipts = _historical_receipts(root)
    workflow = PostTrainingWorkflow(args, root)
    cache_run = workflow.neural_cache_root.parent
    if output == cache_run or cache_run in output.parents:
      raise ValueError("Use a report directory outside the representation cache run")
    profile = workflow.profile()
    profile["source"] = {
      "run": str(root),
      "recorded_stage_receipts": receipts,
      "selected_checkpoint_sha256": workflow.checkpoint_hashes,
      "backbone_forward_counts": dict(workflow.backbone_forwards),
    }
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "profile.json", profile)
    summary = reporting.synthesis(
      output / workflow.report_filename,
      _json(root / "evaluate.json"),
      profile["measurements"],
    )
    atomic_write_json(output / "synthesis.json", summary)
  return {
    "output": str(output),
    "stages": {"profile": "completed", "synthesis": "completed"},
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--run", required=True, help="Trusted historical Phase 3D run")
  parser.add_argument("--output", required=True, help="New directory for reports only")
  parser.add_argument("--config", default="configs/phase3d/workflow.toml")
  parser.add_argument(
    "--mode", choices=("smoke", "pilot", "intermediate", "full"), required=True
  )
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--neural-run", help="Location of a relocated neural cache run")
  parser.add_argument("--phase3a-artifact-dir")
  print(json.dumps(run(parser.parse_args()), indent=2))


if __name__ == "__main__":
  main()
