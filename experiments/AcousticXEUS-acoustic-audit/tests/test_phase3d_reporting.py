import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.artifacts import atomic_write_json
from src.config import file_sha256
from src.phase3b.cache import RepresentationCache
from src.phase3b.experiments import ExperimentSpec
from src.phase3b.targets import ArticulatorySchema
from src.phase3b.training import save_checkpoint
from src.phase3c.acoustic import Config, feature_groups
from src.phase3d import reporting
from src.phase3d.experiments import MATRIX
from src.phase3d.model import Phase3DModel
from src.phase3d.post_training import PostTrainingWorkflow, run
from src.phase3d.workflow import Workflow


@pytest.fixture
def historical_run(tmp_path):
  root = tmp_path / "pilot"
  root.mkdir()
  (root / ".workflow.lock").touch()
  config = "configs/phase3d/workflow.toml"
  vocabulary = ["<blank>", "a", "n"]
  schema = ArticulatorySchema({"manner": ("vowel", "nasal")})
  groups = feature_groups(Config())
  codec = {
    "identity": {"checkpoint_sha256": "fixture-backbone"},
    "dtype": "float32",
    "dimensions": {"final": 4},
    "vocabulary": vocabulary,
    "blank_id": 0,
  }
  representations = {"final": np.arange(12, dtype=np.float32).reshape(3, 4)}
  mask = np.array([True, False, True])
  times = np.array([0.01, 0.03, 0.05])
  logits = np.zeros((3, 3), np.float32)
  cache = RepresentationCache(root / "representations", identity=codec["identity"])
  cache.write("dev", representations, mask, times, {}, original_final_logits=logits)
  rows = [
    {
      "utt_id": name,
      "partition": partition,
      "duration_sec": 0.06,
      "reference": ["a"],
      "recording_cluster": name,
    }
    for name, partition in (("dev", "development"), ("held", "protected"))
  ]
  selection, training = {}, {}
  recognition = {"B0": {"summary": {"micro": {"per": 10, "pfer": None}}}}
  for name in ("D0", "D10"):
    spec = MATRIX[name]
    has_boundary = spec.boundary_supervision != "none"
    model = Phase3DModel(
      {"final": 4},
      5,
      3,
      articulatory_schema=schema if spec.articulatory else None,
      boundary=has_boundary,
      acoustic_groups=groups,
      acoustic_selected=spec.groups,
    )
    path = root / name / "checkpoints" / "best.pt"
    initial = {"validation_micro_per": 20}
    save_checkpoint(
      path,
      {
        "model": model.state_dict(),
        "metadata": model.checkpoint_metadata(),
        "vocabulary": vocabulary,
        "blank_id": 0,
        "best_epoch": 0,
        "best_per": 20,
        "history": [],
        "initial_validation": initial,
        "identity": "fixture",
      },
    )
    selection[name] = {
      "status": "trained",
      "checkpoint": str(path),
      "best_epoch": 0,
      "validation_micro_per": 20,
    }
    training[name] = {
      **selection[name],
      "experiment": ExperimentSpec(
        name,
        ("final",),
        articulatory=spec.articulatory,
        boundary=has_boundary,
        projection_dim=5,
      ).to_dict(),
      "trainable_parameters": model.trainable_parameters,
      "history": [],
      "initial_validation": initial,
    }
    recognition[name] = {"summary": {"micro": {"per": 20, "pfer": None}}}
  artifacts = {
    "preflight": {"config_sha256": file_sha256(config), "synthetic": False},
    "prepare": {"records": rows, "articulatory_schema": schema.to_dict()},
    "extract": {"codec": codec, "storage": "disk"},
    "train": {"experiments": training},
    "select": {"experiments": selection},
    "calibrate": {"experiments": {name: {} for name in selection}},
    "evaluate": {"primary_greedy_results": recognition, "partition": "development"},
  }
  receipts = {}
  for stage in Workflow.stages:
    if stage in {"robustness", "profile", "synthesis"}:
      continue
    path = atomic_write_json(root / f"{stage}.json", artifacts.get(stage, {}))
    receipts[stage] = {"sha256": file_sha256(path), "fingerprint": "historical-code"}
  atomic_write_json(root / "workflow_state.json", receipts)
  atomic_write_json(root / "selection.json", artifacts["select"])
  atomic_write_json(root / "calibration.json", artifacts["calibrate"])

  def observe(samples, *, representations, heads):
    assert samples.ndim == 1 and len(samples)
    assert representations == ("final",) and heads == ("final",)
    return SimpleNamespace(
      representations={"final": np.ones((3, 4), np.float32)},
      valid_mask=mask,
      frame_timestamps_sec=times,
      logits={"final": logits},
      vocabulary=vocabulary,
      blank_id=0,
      stride_samples=320,
      sample_rate=16000,
    )

  recognizer = SimpleNamespace(phase3_ctc_output=observe, _model=torch.nn.Linear(4, 4))
  args = SimpleNamespace(
    run=root,
    output=tmp_path / "reports",
    config=config,
    mode="pilot",
    device="cpu",
    neural_run=None,
    phase3a_artifact_dir=None,
  )
  return args, recognizer


def test_post_training_profiles_and_synthesizes_without_mutating_run(
  historical_run,
  monkeypatch,
):
  args, recognizer = historical_run
  snapshot = {path: file_sha256(path) for path in args.run.rglob("*") if path.is_file()}

  def load_backbone(workflow):
    workflow.checkpoint_sha256 = "fixture-backbone"
    return recognizer

  def samples(_workflow, row):
    assert row["partition"] == "development"
    return np.ones(960, dtype=np.float32)

  def forbidden(*_args, **_kwargs):
    pytest.fail("Reporting reached conditioning, extraction, or training")

  monkeypatch.setattr(Workflow, "_frozen_recognizer", load_backbone)
  monkeypatch.setattr(Workflow, "_samples", samples)
  monkeypatch.setattr(Workflow, "_acoustic_reader", forbidden)
  monkeypatch.setattr(Workflow, "train", forbidden)
  monkeypatch.setattr(Workflow, "evaluate", forbidden)
  monkeypatch.setattr("src.phase3c.inference.extract", forbidden)
  monkeypatch.setattr("src.phase3c.reporting._live", forbidden)
  original = reporting.recognize

  def live(samples, recognizer, model, **kwargs):
    assert not model.acoustic_selected
    assert not model.acoustic_heads.heads
    return original(samples, recognizer, model, **kwargs)

  monkeypatch.setattr(reporting, "recognize", live)
  assert run(args)["stages"] == {"profile": "completed", "synthesis": "completed"}
  profile = json.loads((args.output / "profile.json").read_text())
  d0, d10 = (profile["measurements"][name] for name in ("D0", "D10"))
  assert d0["training_parameters"] == d0["deployment_parameters"]
  assert d10["training_parameters"] > d10["deployment_parameters"]
  assert d10["retained_prediction_equivalence"]["articulatory_heads"] == ["manner"]
  assert d10["retained_prediction_equivalence"]["boundary"] is True
  assert d10["retained_prediction_equivalence"]["ipa"] is True
  assert d10["retained_prediction_equivalence"]["valid_frames"] == 2
  for result in (d0, d10):
    assert result["training_checkpoint_bytes"] > 0
    assert result["deployment_checkpoint_bytes"] > 0
    for key in ("cached_representations", "live_audio"):
      assert result[key]["real_time_factor"] > 0
      assert result[key]["peak_process_rss_bytes"] > 0
      assert result[key]["peak_gpu_allocated_bytes"] is None
  assert profile["source"]["backbone_forward_counts"] == {"profile": 2}
  assert "| D10 |" in (args.output / "phase3d_report.md").read_text()
  assert snapshot == {
    path: file_sha256(path) for path in args.run.rglob("*") if path.is_file()
  }

  workflow = PostTrainingWorkflow(args, args.run)
  workflow.config["robustness"].update(enabled=True, conditions=["gain=-6"])
  result = workflow.robustness()
  assert result["status"] == "completed"
  assert set(result["results"]) == {"D0", "D10"}
  assert workflow.backbone_forwards == {"robustness": 4}


def test_post_training_rejects_changed_receipt(historical_run):
  args, _ = historical_run
  atomic_write_json(args.run / "evaluate.json", {"partition": "protected"})
  with pytest.raises(ValueError, match="Historical evaluate receipt"):
    run(args)
  assert not args.output.exists()


def test_post_training_rejects_mismatched_checkpoint(historical_run):
  args, _ = historical_run
  checkpoint = args.run / "D10" / "checkpoints" / "best.pt"
  payload = torch.load(checkpoint, weights_only=False)
  save_checkpoint(checkpoint, {**payload, "vocabulary": ["<blank>", "e", "n"]})
  with pytest.raises(ValueError, match="checkpoint metadata disagrees"):
    run(args)
  assert not args.output.exists()
