import hashlib
import json
import os

import numpy as np
import pytest

from src.efficiency.distillation import (
  DistillationWeights,
  distillation_loss,
  validate_teacher_cache,
)
from src.efficiency.equivalence import numerical_comparison, prediction_comparison
from src.efficiency.policies import EarlyExitPolicy
from src.efficiency.precision import check_precision
from src.efficiency.truncation import (
  executed_parameter_count,
  full_backbone_to_layer,
  truncate_backbone,
  validate_truncation_architecture,
)
from src.models import phoneticxeus
from src.models.phoneticxeus import PhoneticXEUSRecognizer


def _fake_recognizer():
  torch = pytest.importorskip("torch")
  nn = torch.nn

  class Geometry(nn.Module):
    kernel_size = 1
    stride = 1

  class Frontend(nn.Module):
    def __init__(self):
      super().__init__()
      self.layers = nn.ModuleList([Geometry()])

  class Block(nn.Module):
    def __init__(self, number):
      super().__init__()
      self.number = number
      self.scale = nn.Parameter(torch.tensor(float(number)))

    def forward(self, values, mask):
      return values + self.scale, mask

  class CTC(nn.Module):
    def __init__(self):
      super().__init__()
      self.ctc_lo = nn.Linear(1, 2)

    def softmax(self, values):
      return torch.softmax(self.ctc_lo(values), dim=-1)

  class Encoder(nn.Module):
    def __init__(self, ctc):
      super().__init__()
      self.encoders = nn.ModuleList([Block(index) for index in range(1, 17)])
      self.embed = nn.Identity()
      self.after_norm = nn.Identity()
      self.interctc_layer_idx = (4, 8, 12)
      self.interctc_use_conditioning = True
      self.conditioning_layer = nn.Linear(2, 1, bias=False)
      self.ctc = ctc

    def forward(
      self,
      values,
      lengths,
      prev_states=None,
      masks=None,
      ctc=None,
      max_layer=None,
      return_all_hs=False,
    ):
      mask = ~masks[:, None, :]
      intermediate = []
      for index, block in enumerate(self.encoders, 1):
        if max_layer is not None and index > max_layer:
          break
        values, mask = block(values, mask)
        if index in self.interctc_layer_idx:
          intermediate.append((index, values))
          values = values + self.conditioning_layer(ctc.softmax(values))
      output = self.after_norm(values)
      return (output, intermediate), lengths, None

  class Core(nn.Module):
    def __init__(self):
      super().__init__()
      self.frontend = Frontend()
      self.ctc = CTC()
      self.encoder = Encoder(self.ctc)
      self.normalize = None
      self.preencoder = None
      self.weighted_sum = False

    def _apply_preprocessing(self, speech, lengths):
      return speech.unsqueeze(-1), lengths

    def points_by_frames(self):
      return 1

  core = Core().eval()

  class Outer(nn.Module):
    def __init__(self, model):
      super().__init__()
      self.model = model

  class Recognizer:
    _device = "cpu"
    _model = Outer(core)
    vocabulary = ("<blank>", "a")

    def __init__(self):
      self.verified_checkpoint_sha256 = "fake-checkpoint"
      self.verify_calls = 0

    @staticmethod
    def _validate_waveform(waveform, sampling_rate):
      assert sampling_rate == 16_000
      return np.asarray(waveform, dtype=np.float32)

    def verify_checkpoint(self):
      self.verify_calls += 1
      return "fake-checkpoint"

  return Recognizer(), torch


def _full_layer(recognizer, torch, waveform, layer):
  core = recognizer._model.model
  captured = []
  handle = core.encoder.encoders[layer - 1].register_forward_hook(
    lambda _module, _inputs, output: captured.append(output[0].detach())
  )
  speech = torch.from_numpy(waveform).unsqueeze(0)
  lengths = torch.tensor([len(waveform)])
  try:
    with torch.inference_mode():
      features, feature_lengths = core._apply_preprocessing(speech, lengths)
      padding = torch.zeros((1, len(waveform)), dtype=torch.bool)
      core.encoder(features, feature_lengths, masks=padding, ctc=core.ctc)
  finally:
    handle.remove()
  return captured[0][0].numpy()


def test_actual_truncation_stops_blocks_and_matches_full_representation():
  recognizer, torch = _fake_recognizer()
  waveform = np.linspace(-1, 1, 20, dtype=np.float32)
  full = _full_layer(recognizer, torch, waveform, 12)
  result = truncate_backbone(recognizer, waveform, layer=12)
  np.testing.assert_array_equal(result.representation, full)
  assert result.executed_layers == tuple(range(1, 13))
  assert result.metadata["actual_truncated_execution"] is True
  assert result.logits.shape == (20, 2)
  assert result.frame_timestamps_sec.shape == (20,)
  counts = executed_parameter_count(recognizer, 12)
  assert 0 < counts["executed_parameters"] < counts["total_parameters"]
  assert counts["resident_parameters"] == counts["total_parameters"]
  assert (
    counts["truncated_executed_parameters"]
    < counts["full_executed_parameters"]
  )


def test_matched_full_path_and_repeated_truncation_reuse_verified_identity():
  recognizer, _ = _fake_recognizer()
  waveform = np.linspace(-1, 1, 20, dtype=np.float32)
  full = full_backbone_to_layer(
    recognizer, waveform, layer=12, profile_components=True
  )
  first = truncate_backbone(recognizer, waveform, layer=12)
  second = truncate_backbone(recognizer, waveform, layer=12)
  np.testing.assert_array_equal(first.representation, full.representation)
  np.testing.assert_array_equal(first.logits, full.logits)
  np.testing.assert_array_equal(second.logits, first.logits)
  assert full.executed_layers == tuple(range(1, 17))
  assert first.executed_layers == tuple(range(1, 13))
  assert first.metadata["checkpoint_sha256"] == "fake-checkpoint"
  assert first.metadata["checkpoint_identity_reused_without_hashing"] is True
  assert set(full.metadata["component_latency_sec"]) == {
    "input_preparation_sec",
    "preprocessing_sec",
    "encoder_execution_sec",
    "ctc_projection_sec",
    "output_materialization_sec",
  }
  assert recognizer.verify_calls == 0


def test_checkpoint_hash_is_cached_and_explicit_revalidation_is_fail_closed(
  tmp_path, monkeypatch
):
  checkpoint = tmp_path / "model.safetensors"
  checkpoint.write_bytes(b"checkpoint")
  expected = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
  calls = []

  def digest(path):
    calls.append(path)
    return expected

  monkeypatch.setattr("src.config.file_sha256", digest)
  monkeypatch.setattr(phoneticxeus, "CHECKPOINT_SHA256", expected)
  recognizer = object.__new__(PhoneticXEUSRecognizer)
  recognizer._snapshot = tmp_path
  recognizer._verified_checkpoint_sha256 = None
  assert recognizer.verify_checkpoint() == expected
  assert recognizer.verify_checkpoint() == expected
  assert len(calls) == 1
  assert recognizer.revalidate_checkpoint() == expected
  assert len(calls) == 2

  monkeypatch.setattr("src.config.file_sha256", lambda _path: "wrong")
  with pytest.raises(RuntimeError, match="differ from the pinned"):
    recognizer.revalidate_checkpoint()
  with pytest.raises(RuntimeError, match="has not been successfully verified"):
    _ = recognizer.verified_checkpoint_sha256


def test_truncation_fails_closed_for_bad_layer_or_training_mode():
  recognizer, _ = _fake_recognizer()
  with pytest.raises(ValueError, match="1..16"):
    validate_truncation_architecture(recognizer, 17)
  recognizer._model.model.train()
  with pytest.raises(RuntimeError, match="eval mode"):
    validate_truncation_architecture(recognizer, 12)


def test_equivalence_metrics_and_prediction_per():
  values = np.array([[1.0, 2.0]])
  assert numerical_comparison(values, values.copy(), atol=0, rtol=0)["equivalent"]
  changed = numerical_comparison(values, values + 0.1, atol=0, rtol=0)
  assert not changed["equivalent"]
  full = np.array([[0, 2], [0, 3], [3, 0]], dtype=float)
  truncated = full.copy()
  report = prediction_comparison(full, truncated, ("<blank>", "a"), 0, reference=["a"])
  assert report["equivalent"] is True
  assert report["per_difference"] == 0


def test_early_exit_is_full_by_default_and_adaptive_is_fail_closed():
  assert EarlyExitPolicy().decide(architecture="B2").layer is None
  fixed = EarlyExitPolicy.from_config({"mode": "fixed", "fixed_layer": 12})
  assert fixed.decide(architecture="B2").layer == 12
  mapped = EarlyExitPolicy.from_config(
    {"mode": "architecture", "architecture_layers": {"B2": 12}}
  )
  assert mapped.decide(architecture="B2").layer == 12
  assert mapped.decide(architecture="B5").fallback_to_full
  with pytest.raises(ValueError, match="disabled by default"):
    EarlyExitPolicy.from_config(
      {"mode": "confidence", "threshold": 0.9, "calibration_fingerprint": "x"}
    )
  adaptive = EarlyExitPolicy.from_config(
    {
      "mode": "confidence",
      "threshold": 0.8,
      "calibration_fingerprint": "x",
      "adaptive_enabled": True,
    }
  )
  decision = adaptive.decide(
    architecture="future", layer=8, logits=np.array([[0.0, 10.0]])
  )
  assert decision.layer == 8


def test_precision_support_is_explicit():
  assert check_precision("float32", "cpu").supported
  assert not check_precision("float16", "cpu").supported
  assert check_precision("dynamic_int8", "cpu").supported


def test_distillation_losses_and_teacher_cache_fingerprints(tmp_path):
  torch = pytest.importorskip("torch")
  student = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], requires_grad=True)
  teacher = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
  hidden = torch.ones((1, 2, 2), requires_grad=True)
  mask = torch.tensor([[True, False]])
  loss, parts = distillation_loss(
    student_logits=student,
    mask=mask,
    weights=DistillationWeights(ctc=1, posterior=1, hidden=1, temperature=2),
    ctc_loss=student.sum() * 0 + 0.5,
    teacher_logits=teacher,
    student_hidden=hidden,
    teacher_hidden=torch.zeros_like(hidden),
  )
  assert loss.requires_grad
  assert set(parts) == {"ctc", "posterior", "hidden"}

  artifact = tmp_path / "teacher.npz"
  artifact.write_bytes(b"teacher")
  digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
  metadata = tmp_path / "teacher.json"
  metadata.write_text(
    json.dumps(
      {
        "checkpoint_sha256": "checkpoint",
        "cohort_fingerprint": "cohort",
        "artifact": artifact.name,
        "artifact_sha256": digest,
        "kind": "posteriors",
      }
    )
  )
  payload = validate_teacher_cache(
    metadata,
    expected_checkpoint_sha256="checkpoint",
    expected_cohort_fingerprint="cohort",
  )
  assert payload["kind"] == "posteriors"


@pytest.mark.integration
@pytest.mark.skipif(
  os.environ.get("ACOUSTICXEUS_RUN_PHASE4_CHECKPOINT") != "1",
  reason="requires the locally cached pinned checkpoint and explicit opt-in",
)
def test_real_checkpoint_layer12_truncation_equivalence():
  recognizer = PhoneticXEUSRecognizer.load(device="cpu", local_files_only=True)
  waveform = np.zeros(16_000, dtype=np.float32)
  report = truncate_backbone(recognizer, waveform, layer=12)
  matched_full = full_backbone_to_layer(
    recognizer, waveform, layer=12, profile_components=True
  )
  full = recognizer.phase3_ctc_output(waveform, representations=("12",), heads=("12",))
  np.testing.assert_allclose(
    report.representation, full.representations["12"], atol=1e-5, rtol=1e-5
  )
  np.testing.assert_allclose(report.logits, full.logits["12"], atol=1e-5, rtol=1e-5)
  np.testing.assert_allclose(
    matched_full.representation, full.representations["12"], atol=1e-5, rtol=1e-5
  )
  np.testing.assert_allclose(
    matched_full.logits, full.logits["12"], atol=1e-5, rtol=1e-5
  )
  assert report.executed_layers == tuple(range(1, 13))
  assert matched_full.executed_layers == tuple(
    range(1, len(recognizer._model.model.encoder.encoders) + 1)
  )
