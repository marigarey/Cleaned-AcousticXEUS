"""Phase 3D matched acoustic-supervision workflow."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from src.artifacts import atomic_write_json, sha256_json
from src.config import file_sha256, load_toml
from src.phase3b.experiments import select_experiments
from src.phase3b.workflow import Workflow as Phase3BWorkflow
from src.phase3c.cache import AcousticCache
from src.phase3c.evaluation import paired
from src.phase3c.workflow import Workflow as Phase3CWorkflow

from . import reporting
from .boundary import AcousticBoundaryTeacher, BoundaryTeacherConfig
from .data import AcousticSupervisionDataset
from .experiments import MATRIX, select
from .model import Phase3DModel


class Workflow(Phase3CWorkflow):
  """Reuse Phase 3B cohorts and Phase 3C sidecars without acoustic inputs."""

  model_class = Phase3DModel
  report_filename = "phase3d_report.md"
  stages = {**Phase3CWorkflow.stages, "synthesis": ("evaluate", "profile")}

  @staticmethod
  def load_workflow_config(path):
    changes = load_toml(path)
    base = Phase3CWorkflow.load_workflow_config(path.parent / changes["base_workflow"])

    def overlay(left, right):
      result = dict(left)
      for key, value in right.items():
        result[key] = (
          overlay(result[key], value)
          if isinstance(value, dict) and isinstance(result.get(key), dict)
          else value
        )
      return result

    return overlay(base, changes)

  def __init__(self, args):
    requested = args.experiment
    # Phase 3C performs the shared cohort/cache setup. Give it a harmless
    # placeholder before replacing its conditioning matrix with Phase 3D specs.
    args.experiment = ["C0"]
    try:
      super().__init__(args)
    finally:
      args.experiment = requested
    settings = self.config.get("phase3d", {})
    names = requested or settings.get("experiments", ["D0", "D5", "D8", "D10"])
    specs = select(names, self.config.get("experiments", {}))
    self.matrix = {name: spec.to_dict() for name, spec in specs.items()}
    base = select_experiments([self.reference], self.config.get("ablations"))[
      self.reference
    ]
    self.selected = {
      name: replace(
        base,
        experiment_id=name,
        articulatory=spec.articulatory,
        boundary=spec.boundary_supervision != "none",
      )
      for name, spec in specs.items()
    }
    teacher_settings = self.config.get("boundary_teacher", {})
    self.boundary_teacher = AcousticBoundaryTeacher(
      BoundaryTeacherConfig(**teacher_settings)
    )
    self.loss_settings = self.config.get("losses", {})
    self.acoustic_cache_attached = bool(args.acoustic_cache_dir)
    self.code_sha256 = sha256_json(
      [
        self.code_sha256,
        [
          (path.name, file_sha256(path))
          for path in sorted(Path(__file__).parent.glob("*.py"))
        ],
      ]
    )
    self.external_identity.append(["phase3d", self.reference, self.matrix])

  def _acoustic_reader(self, row):
    if self._sidecar is None and self.acoustic_cache_attached:
      settings = {**self.config.get("acoustic_cache", {}), "mode": "readonly"}
      self._sidecar = AcousticCache(
        self.cache_root,
        self.acoustic_identity,
        **settings,
      )
    return super()._acoustic_reader(row)

  def _dataset(self, partition, *, include_spans=False, teacher=None, experiment=None):
    source = Phase3BWorkflow._dataset(
      self,
      partition,
      include_spans=include_spans,
      teacher=teacher,
      experiment=experiment,
    )
    if experiment is None:
      return source
    if self._current_stats is None:
      path = self.root / "normalize.json"
      self._current_stats = json.loads(path.read_text()) if path.is_file() else None
    teacher = self.boundary_teacher
    if experiment in {"E3", "E4", "E5"}:
      from .residual_boundary import refined_teacher

      teacher = refined_teacher(teacher.config)
    return AcousticSupervisionDataset(
      source,
      self._acoustic_reader,
      self.matrix[experiment],
      self._current_stats,
      teacher,
      seed=self.seed,
      allow_agreeing_overlap=experiment == "E5",
      minimum_boundary_reliability=self.loss_settings.get(
        "minimum_boundary_reliability", 0.25
      ),
    )

  def _model(self, name):
    model = Phase3BWorkflow._model(self, name)
    spec = self.matrix[name]
    model.configure_acoustic_heads(
      self.groups,
      spec["groups"],
      hidden_dim=self.config.get("acoustic_heads", {}).get("hidden_dim"),
      dropout=self.config.get("acoustic_heads", {}).get("dropout", 0.0),
    )
    if spec["parameter_match"]:
      comparison = Phase3BWorkflow._model(self, name)
      base_count = comparison.trainable_parameters
      comparison.configure_acoustic_heads(
        self.groups,
        MATRIX["D5"].groups,
        hidden_dim=self.config.get("acoustic_heads", {}).get("hidden_dim"),
        dropout=self.config.get("acoustic_heads", {}).get("dropout", 0.0),
      )
      extra = comparison.trainable_parameters - base_count
      if name in {"E1", "E4", "E5"}:
        from .residual_boundary import initialize_refinement

        initialize_refinement(model, extra, self.seed)
      else:
        model.match_capacity(extra)
    return model

  def _optimization_settings(self, spec):
    result = Phase3BWorkflow._optimization_settings(self, spec)
    experiment = self.matrix[spec.experiment_id]
    result.update(
      acoustic_weight=self.loss_settings.get("acoustic_weight", 0.02)
      if experiment["groups"]
      else 0.0,
      boundary_weight=self.loss_settings.get("boundary_weight", 0.05)
      if experiment["boundary_supervision"] in {"annotated", "combined"}
      else 0.0,
      acoustic_boundary_weight=self.loss_settings.get("acoustic_boundary_weight", 0.02)
      if experiment["boundary_supervision"] in {"acoustic", "combined"}
      else 0.0,
      articulatory_weight=self.loss_settings.get("articulatory_weight", 0.1)
      if experiment["articulatory"]
      else 0.0,
      acoustic_huber_delta=self.loss_settings.get("huber_delta", 1.0),
      acoustic_group_weights=self.loss_settings.get("group_weights"),
      allow_auxiliary_only=experiment.get("include_unannotated", False),
      match_full_update_budget=self.config.get("phase3d", {}).get(
        "matched_updates", True
      ),
      workers=0,
    )
    normalization = self.root / "normalize.json"
    if normalization.is_file():
      result["acoustic_normalization_sha256"] = file_sha256(normalization)
    return result

  def verify_initial_head(self, spec, model, dataset, vocabulary, blank_id, a7):
    return Phase3BWorkflow.verify_initial_head(
      self, spec, model, dataset, vocabulary, blank_id, a7
    )

  def _boundary_preparation(self, stage):
    # Phase3C only prepares sidecars/normalization when groups are active.
    # Boundary-only E arms need the same sidecars and training normalization,
    # but must not enable any reconstruction heads or losses.
    if not ({"E2", "E3", "E4", "E5"} & self.matrix.keys()):
      return stage()
    original = self.matrix
    try:
      self.matrix = {**original, "_preparation_only": {"groups": list(MATRIX["D5"].groups)}}
      return stage()
    finally:
      self.matrix = original

  def acoustic(self):
    return self._boundary_preparation(super().acoustic)

  def normalize(self):
    return self._boundary_preparation(super().normalize)

  def train(self):
    followup = {"E2", "E3", "E4", "E5"} & self.selected.keys()
    if followup:
      from .residual_boundary import audit_training_support

      audit = {}
      for name in sorted(followup):
        spec = self.selected[name]
        dataset = self._dataset("training", include_spans=spec.known_span_training,
                                experiment=name)
        audit[name] = audit_training_support(dataset, combined=name == "E5")
      atomic_write_json(self.root / "residual_boundary_support.json", audit)
    result = Phase3BWorkflow.train(self)
    atomic_write_json(
      self.root / "deployment.json",
      {
        "requires_external_acoustic_extraction": False,
        "training_only_heads": "acoustic reconstruction",
        "reference": self.reference,
        "experiments": self.matrix,
      },
    )
    return result

  def evaluate(self):
    result = Phase3BWorkflow.evaluate(self)
    models = result["primary_greedy_results"]
    result["matched_phase3d_comparisons"] = {}
    if "D0" in models:
      repetitions = self.mode_settings.get("bootstrap_repetitions", 200)
      for name, entry in models.items():
        if name in {"B0", "D0"} or "rows" not in entry:
          continue
        result["matched_phase3d_comparisons"][name] = paired(
          entry["rows"],
          models["D0"]["rows"],
          repetitions=repetitions,
          seed=self.seed,
        )
    return result

  def _checkpoint_path(self, name):
    selected = json.loads((self.root / "select.json").read_text())
    return Path(selected["experiments"][name]["checkpoint"])

  def profile(self):
    return reporting.profile(self)

  def robustness(self):
    return reporting.robustness(self)

  def synthesis(self):
    evaluation = json.loads((self.root / "evaluate.json").read_text())
    profile = json.loads((self.root / "profile.json").read_text())
    return reporting.synthesis(
      self.root / self.report_filename, evaluation, profile["measurements"]
    )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", default="configs/phase3d/workflow.toml")
  parser.add_argument(
    "--mode",
    choices=("smoke", "diagnostic", "pilot", "intermediate", "full"),
    default="smoke",
  )
  parser.add_argument("--output")
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--reference")
  parser.add_argument("--cohort-run")
  parser.add_argument("--neural-run")
  parser.add_argument("--acoustic-cache-dir")
  parser.add_argument("--reviewed", action="store_true")
  parser.add_argument("--synthetic", action="store_true")
  parser.add_argument("--resume", action="store_true")
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("--evaluate-protected", action="store_true")
  parser.add_argument("--stage", action="append", choices=tuple(Workflow.stages))
  parser.add_argument("--experiment", action="append")
  parser.set_defaults(
    recipe=None,
    initialize_from=None,
    freeze_head=False,
    phase3a_artifact_dir=None,
    storage=None,
  )
  print(json.dumps(Workflow(parser.parse_args()).run(), indent=2))


if __name__ == "__main__":
  main()
