import numpy as np
import pytest
import torch

from src.phase3b.data import collate_sequences
from src.phase3b.model import Phase3BModel
from src.phase3c.acoustic import MEASURED, Track
from src.phase3c.cache import AcousticCache
from src.phase3d.boundary import AcousticBoundaryTeacher, BoundaryTeacherConfig
from src.phase3d.cache import REQUIRED_IDENTITY_FIELDS, verify_cache_compatibility
from src.phase3d.evaluation import boundary_event_metrics
from src.phase3d.experiments import MATRIX
from src.phase3d.inference import assert_deployment_equivalence
from src.phase3d.losses import AcousticReconstructionLoss, Phase3DLoss
from src.phase3d.model import Phase3DModel
from src.phase3d.targets import combine_boundary_targets, shuffled_acoustic_targets
from src.phase3d.training import load_checkpoint, save_checkpoint

GROUPS = {"pitch": ["f0", "confidence"], "energy": ["rms"]}


def test_reconstruction_masks_nan_unavailable_and_zero_reliability():
  prediction = {"pitch": torch.tensor([[[1.0, 100.0], [2.0, 3.0]]], requires_grad=True)}
  target = torch.tensor([[[0.0, float("nan"), 0.0, 0.0], [0.0, 4.0, 0.0, 0.0]]])
  valid = torch.tensor([[[True, True, False, False], [True, True, False, False]]])
  reliability = torch.tensor([[[1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]])
  result = AcousticReconstructionLoss(GROUPS)(prediction, target, valid, reliability)
  assert torch.isfinite(result["loss"])
  assert result["valid_targets"] == 3
  assert result["reliability_support"] == 2
  result["loss"].backward()
  assert prediction["pitch"].grad[0, 0, 0] != 0
  assert prediction["pitch"].grad[0, 1, 0] == 0


def test_reconstruction_normalizes_features_and_groups_equally():
  groups = {"wide": ["a", "b", "c"], "narrow": ["d"]}
  predictions = {
    "wide": torch.full((1, 1, 3), 1.0),
    "narrow": torch.full((1, 1, 1), 3.0),
  }
  targets = torch.zeros((1, 1, 4))
  valid = torch.ones_like(targets, dtype=torch.bool)
  reliability = torch.ones_like(targets)
  result = AcousticReconstructionLoss(groups, delta=10)(
    predictions, targets, valid, reliability
  )
  assert result["group_losses"]["wide"] == pytest.approx(0.5)
  assert result["group_losses"]["narrow"] == pytest.approx(4.5)
  assert result["loss"] == pytest.approx(2.5)


def test_entirely_missing_group_is_safe_and_connected():
  prediction = {"pitch": torch.randn(1, 2, 2, requires_grad=True)}
  target = torch.full((1, 2, 3), float("nan"))
  valid = torch.zeros_like(target, dtype=torch.bool)
  result = AcousticReconstructionLoss(GROUPS)(
    prediction, target, valid, torch.zeros_like(target)
  )
  assert result["loss"] == 0
  result["loss"].backward()
  assert prediction["pitch"].grad.count_nonzero() == 0


def test_acoustic_gradient_reaches_adapter_and_inputs_stay_detached():
  model = Phase3DModel(
    {"final": 4},
    5,
    3,
    dropout=0,
    acoustic_groups=GROUPS,
    acoustic_selected=("pitch",),
  )
  features = torch.randn(1, 3, 4, requires_grad=True)
  mask = torch.ones((1, 3), dtype=torch.bool)
  output = model({"final": features}, mask)
  output["acoustic_predictions"]["pitch"].square().sum().backward()
  assert features.grad is None
  assert any(
    parameter.grad is not None and parameter.grad.abs().sum()
    for parameter in model.fusion.parameters()
  )


def test_phase3d_model_has_no_acoustic_inference_argument_and_deploys_equivalently():
  model = Phase3DModel(
    {"final": 4},
    5,
    3,
    dropout=0,
    boundary=True,
    acoustic_groups=GROUPS,
    acoustic_selected=("pitch",),
  )
  features = {"final": torch.randn(1, 3, 4)}
  mask = torch.ones((1, 3), dtype=torch.bool)
  assert assert_deployment_equivalence(model, features, mask)
  with pytest.raises(TypeError):
    model(features, mask, acoustic=(None, None, None))


def test_boundary_teacher_detects_synthetic_transition_and_one_to_one_metrics():
  frames = 21
  values = np.zeros((frames, 3), np.float32)
  values[10, 0] = 8
  values[10, 1] = 5
  values[10:, 2] = 1
  track = Track(
    values,
    np.full_like(values, MEASURED, dtype=np.uint8),
    np.ones_like(values),
    np.arange(frames) * 0.01,
    np.ones(frames, bool),
    {
      "spectral": ["flux"],
      "energy": ["energy_change"],
      "pitch": ["voicing_probability"],
    },
    {"hop_sec": 0.01},
  )
  teacher = AcousticBoundaryTeacher(
    BoundaryTeacherConfig(
      smoothing_sec=0.005,
      peak_threshold=0.2,
      confidence_threshold=0.1,
    )
  )
  result = teacher.generate(track)
  assert len(result.events) == 1
  assert result.times[result.events[0]] == pytest.approx(0.1, abs=0.02)
  metrics = boundary_event_metrics(result.targets, result.times, [0.1])
  assert metrics["within_20ms"]["true_positives"] == 1


def test_combined_boundaries_prioritize_annotations_and_mask_unknowns():
  result = combine_boundary_targets(
    [0, 1, np.nan, np.nan],
    [1, 0, 1, 0],
    [1, 1, 0.8, 0.1],
    mode="combined",
    minimum_reliability=0.5,
    frame_valid=[True, True, True, False],
  )
  np.testing.assert_allclose(result["boundary"][:2], [0, 1])
  assert np.isnan(result["acoustic_boundary"][:2]).all()
  assert result["acoustic_boundary"][2] == 1
  assert np.isnan(result["acoustic_boundary"][3])


def test_shuffled_target_is_deterministic_and_utterance_specific():
  values = np.arange(12).reshape(4, 3)
  valid = np.ones_like(values, bool)
  reliability = np.ones_like(values, float)
  first = shuffled_acoustic_targets(
    values, valid, reliability, seed=7, utterance_id="a"
  )[0]
  second = shuffled_acoustic_targets(
    values, valid, reliability, seed=7, utterance_id="a"
  )[0]
  other = shuffled_acoustic_targets(
    values, valid, reliability, seed=7, utterance_id="b"
  )[0]
  np.testing.assert_array_equal(first, second)
  assert not np.array_equal(first, other)


def test_partial_ctc_eligibility_does_not_fabricate_targets():
  outputs = {
    "ipa_logits": torch.randn(2, 3, 3, requires_grad=True),
    "articulatory_logits": {},
    "boundary_logits": None,
    "acoustic_predictions": {},
  }
  batch = {
    "mask": torch.ones((2, 3), dtype=torch.bool),
    "input_lengths": torch.tensor([3, 3]),
    "targets": torch.tensor([1]),
    "target_lengths": torch.tensor([1, 0]),
    "ctc_eligible": torch.tensor([True, False]),
    "frame_targets": {},
  }
  result = Phase3DLoss(0)(outputs, batch)
  assert result["ctc_examples"] == 1 and result["ctc_targets"] == 1
  result["total"].backward()
  assert outputs["ipa_logits"].grad[1].count_nonzero() == 0


def test_collation_preserves_phase3d_targets():
  item = {
    "utt_id": "u",
    "representations": {"final": np.ones((2, 4), np.float32)},
    "valid_mask": np.ones(2, bool),
    "timestamps": np.array([0.01, 0.02]),
    "targets": {
      "acoustic_targets": np.ones((2, 3), np.float32),
      "acoustic_valid": np.ones((2, 3), bool),
      "acoustic_reliability": np.ones((2, 3), np.float32),
      "acoustic_boundary": np.array([0, 1], np.float32),
      "acoustic_boundary_reliability": np.ones(2, np.float32),
    },
    "record": {"reference": ["a"]},
    "ctc_target": [1],
    "ctc_rejection": None,
  }
  batch = collate_sequences([item])
  assert batch["frame_targets"]["acoustic_targets"].shape == (1, 2, 3)
  assert batch["frame_targets"]["acoustic_boundary"].shape == (1, 2)


def test_matrix_is_complete_and_d0_is_neural_only():
  assert list(MATRIX) == [
    *(f"D{i}" for i in range(11)),
    "D-shuffled",
    "D-pm",
    "D11", "D12", "D13",
    *(f"D-minus-{group}" for group in ("pitch", "formants", "spectral", "energy", "harmonicity", "temporal")),
  ]
  assert not MATRIX["D0"].groups and MATRIX["D0"].boundary_supervision == "none"
  assert MATRIX["D10"].articulatory


def test_d0_matches_phase3b_and_phase3d_checkpoint_round_trip(tmp_path):
  torch.manual_seed(12)
  baseline = Phase3BModel({"final": 4}, 5, 3, dropout=0)
  control = Phase3DModel({"final": 4}, 5, 3, dropout=0)
  control.load_state_dict(baseline.state_dict(), strict=False)
  frames = {"final": torch.randn(2, 3, 4)}
  mask = torch.tensor([[True, True, True], [True, True, False]])
  expected = baseline(frames, mask)["ipa_logits"]
  torch.testing.assert_close(control(frames, mask)["ipa_logits"], expected)
  path = tmp_path / "resume.pt"
  save_checkpoint(path, {"model": control.state_dict(), "epoch": 1})
  restored = Phase3DModel({"final": 4}, 5, 3, dropout=0)
  state = load_checkpoint(path, restored)
  assert state["epoch"] == 1
  torch.testing.assert_close(restored(frames, mask)["ipa_logits"], expected)


def test_cache_compatibility_checks_every_required_identity():
  identity = {name: {"value": name} for name in REQUIRED_IDENTITY_FIELDS}
  assert verify_cache_compatibility(identity, dict(identity))
  changed = {**identity, "frame_alignment": {"value": "other"}}
  with pytest.raises(ValueError, match="frame_alignment"):
    verify_cache_compatibility(identity, changed)
  incomplete = dict(identity)
  incomplete.pop("normalization_identity")
  with pytest.raises(ValueError, match="Incomplete"):
    verify_cache_compatibility(incomplete, identity)


def test_read_only_acoustic_cache_rejects_missing_shards(tmp_path):
  cache = AcousticCache(tmp_path, {"fixture": 1}, mode="readonly")
  with pytest.raises(ValueError, match="read-only"):
    cache.get({"utterance": "missing"}, lambda: pytest.fail("must not compute"))
  assert cache.writes == 0 and not list(tmp_path.glob("*.npz"))
