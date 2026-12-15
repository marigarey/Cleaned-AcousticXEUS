import itertools
import json
import os
import subprocess
import sys
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.special import log_softmax, softmax
from torch import nn

from src.diagnostics.ctc_context import greedy_runs, render
from src.models.phoneticxeus import PhoneticXEUSRecognizer
from src.phase3.adaptive import GatingNetwork, ctc_gating_loss, gating_features
from src.phase3.cache import CacheError, LogitCache, estimate_logit_storage
from src.phase3.calibration import Calibration, calibrate_heads, calibrate_logits
from src.phase3.corpus import split_development
from src.phase3.decoding import greedy_decode, prefix_beam_decode
from src.phase3.evaluation import confidence_events, grid_candidates, score
from src.phase3.experiments import decode_experiment, named_experiments
from src.phase3.extraction import MOCK_VOCABULARY, mock_rows
from src.phase3.fusion import fuse_dynamic, fuse_logits, normalize_weights
from src.phase3.representation_fusion import RepresentationFusion
from src.phase3.training import ctc_target

VOCAB = MOCK_VOCABULARY


def test_identity_and_repeat_behavior_matches_phase2_rendering():
  path = [2, 2, 0, 2, 1, 1, 0]
  logits = np.eye(len(VOCAB))[path] * 10
  decoded, info = decode_experiment(
    {"final": logits}, VOCAB, 0, named_experiments()["A0"], duration_sec=0.14
  )
  original = render(
    greedy_runs(np.array(path), np.arange(7) * 0.02, VOCAB, 0, 0.02, 0.14)
  )
  assert (decoded.raw_phones, decoded.processed_ipa) == (
    original.raw_phones,
    original.processed_ipa,
  )
  assert decoded.tokens == ("t͡ʃ", "t͡ʃ", "a")
  assert len(info["phone_confidence_proxy"]) == 3
  assert greedy_decode(logits[:0], VOCAB, 0).tokens == ()
  assert greedy_decode(logits[[2]], VOCAB, 0).tokens == ()


def test_calibration_moves_blank_down_and_preserves_equivalent_odds():
  logits = np.array([[2, 1, 0, -1]], dtype=np.float32)
  np.testing.assert_array_equal(calibrate_logits(logits, 0), logits)
  scaled = calibrate_logits(logits, 0, Calibration(temperature=2))
  np.testing.assert_array_equal(scaled, logits / 2)
  biased = calibrate_logits(logits, 0, Calibration(blank_bias=-2))
  assert softmax(biased, axis=-1)[0, 0] < softmax(logits, axis=-1)[0, 0]
  assert greedy_decode(biased, VOCAB, 0).tokens == ("a",)
  for alternative in (
    Calibration(nonblank_bias=2),
    Calibration(blank_odds_scale=np.exp(-2)),
  ):
    np.testing.assert_allclose(
      softmax(biased, axis=-1),
      softmax(calibrate_logits(logits, 0, alternative), axis=-1),
    )
  heads = calibrate_heads(
    {"4": logits, "final": logits},
    0,
    per_head={
      "final": Calibration(blank_bias=-2),
    },
  )
  np.testing.assert_array_equal(heads["4"], logits)
  np.testing.assert_array_equal(heads["final"], biased)
  with pytest.raises(ValueError, match="temperature"):
    calibrate_logits(logits, 0, Calibration(temperature=0))


def test_static_and_dynamic_fusion_stable_and_normalized():
  a = np.array([[1000, 999, -2000, 800], [32, 10, -1900, 45.0]])
  b = np.array([[10, 2, -2010, 8], [30, 50, -1950, 40.0]])
  heads = ("4", "final")
  logits = dict(zip(heads, [a, b], strict=True))
  mix = np.array([0.3, 0.7])
  np.testing.assert_allclose(normalize_weights(mix * 1e300, heads), mix)
  methods = {
    method: fuse_logits(logits, heads=heads, weights=mix, method=method)
    for method in ("probability", "log_probability", "logit")
  }
  for value in methods.values():
    assert np.isfinite(value).all()
    np.testing.assert_allclose(np.exp(value).sum(axis=-1), 1)
  assert not np.allclose(methods["probability"], methods["logit"])
  np.testing.assert_allclose(methods["log_probability"], methods["logit"])
  np.testing.assert_allclose(
    fuse_dynamic(logits, heads=heads, frame_weights=mix), methods["probability"]
  )
  np.testing.assert_allclose(
    fuse_logits(logits, heads=heads, weights=[1, 0]), log_softmax(a, axis=-1)
  )
  with pytest.raises(ValueError, match="aligned"):
    fuse_logits({"4": a, "final": b[:1]}, heads=heads, weights=mix)


def test_beam_agrees_with_exhaustive_ctc_and_handles_padding():
  rng = np.random.default_rng(7)
  for frames in range(5):
    logits = rng.normal(size=(frames, len(VOCAB))) * 2
    logp = log_softmax(logits, axis=-1)
    exact = defaultdict(float)
    for path in itertools.product(range(len(VOCAB)), repeat=frames):
      collapsed = tuple(
        value
        for i, value in enumerate(path)
        if value and (i == 0 or value != path[i - 1])
      )
      exact[collapsed] += np.exp(sum(logp[i, token] for i, token in enumerate(path)))
    decoded = prefix_beam_decode(logits, VOCAB, 0, beam_width=1000)
    assert decoded.token_ids == max(exact, key=exact.get)
    assert np.exp(decoded.score) == pytest.approx(max(exact.values()))
  logits = np.eye(len(VOCAB))[[2, 0, 2, 3]] * 1000
  mask = np.array([True, True, True, False])
  logits[~mask] = np.nan
  for method in (greedy_decode, prefix_beam_decode):
    assert method(logits, VOCAB, 0, valid_mask=mask).tokens == ("t͡ʃ", "t͡ʃ")


def test_rule_and_trainable_gates_mask_padding_and_do_not_use_references():
  logits = {
    "12": np.eye(4)[[1, 1, 2, 2]] * 8,
    "final": np.eye(4)[[0, 3, 0, 3]] * 8,
  }
  gate_config = named_experiments()["A8"]
  decoded, info = decode_experiment(
    logits, VOCAB, 0, gate_config, duration_sec=0.1, include_frame_outputs=True
  )
  assert info["frame_weights"][0, 0] > info["frame_weights"][1, 0]
  np.testing.assert_allclose(info["frame_weights"].sum(axis=-1), 1)
  assert set(info["frame_uncertainty"]) >= {"entropy", "jensen_shannon"}
  padded = {
    name: np.pad(value, ((0, 3), (0, 0)), constant_values=1e5)
    for name, value in logits.items()
  }
  masked, masked_info = decode_experiment(
    padded,
    VOCAB,
    0,
    gate_config,
    duration_sec=0.1,
    valid_mask=np.r_[[True] * 4, [False] * 3],
    include_frame_outputs=True,
  )
  assert decoded == masked
  np.testing.assert_array_equal(info["frame_weights"], masked_info["frame_weights"])
  heads = tuple(logits)
  features = torch.from_numpy(gating_features(logits, 0, 0.1)).unsqueeze(0)
  frozen = {
    name: torch.tensor(value[None], dtype=torch.float32, requires_grad=True)
    for name, value in logits.items()
  }
  for utterance in (False, True):
    gate = GatingNetwork(heads, utterance_level=utterance)
    weights = gate(features)
    assert torch.allclose(weights.sum(-1), torch.ones_like(weights[..., 0]))
    if utterance:
      assert torch.equal(weights[:, 0], weights[:, -1])
      extra = torch.ones((1, 3, features.size(-1))) * 1000
      full = torch.cat((features, extra), dim=1)
      valid = torch.tensor([[True] * 4 + [False] * 3])
      torch.testing.assert_close(gate(full, valid)[:, :4], weights)
    loss = ctc_gating_loss(
      frozen,
      weights,
      torch.tensor([1, 2]),
      torch.tensor([4]),
      torch.tensor([2]),
      0,
      heads,
    )
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in gate.parameters())
    assert all(x.grad is None for x in frozen.values())


def test_invalid_ctc_targets_and_confidence_event():
  assert ctc_target(["a", "a"], VOCAB, 0, 2)[1] == "ctc_target_too_long"
  assert ctc_target(["a", "a"], VOCAB, 0, 3) == ([1, 1], None)
  for phone in ("<blank>", "<unk>", "x"):
    assert ctc_target([phone], VOCAB, 0, 3)[0] is None
  record = {
    "utt_id": "r",
    "cohort": "known_span",
    "language": "x",
    "recording_id": "r",
    "recording_cluster": "r",
    "duration_sec": 0.2,
    "reference": ["a", "t͡ʃ"],
  }
  row = score(record, ["a", "n", "n"])
  row["phone_confidence_proxy"] = [0.8, 0.5, 0.2]
  assert list(confidence_events([row])) == [(0.8, 1), (0.5, 0), (0.2, 0)]
  assert score(record, [], error="failure")["deletions"] == 2


def test_isolation_includes_unknown_parents_transitive_aliases_and_pcm_duplicates():
  rows = mock_rows()
  rows[0]["intervals"] = []
  rows[1]["decoded_pcm_fingerprint"] = rows[0]["decoded_pcm_fingerprint"]
  for row in rows[1:3]:
    row.update(speaker_id="linked-speaker", speaker_reliable=True)
  rows[3]["source_kind"] = "recovered"
  rows[4]["source_recording_sha256"] = rows[3]["source_recording_sha256"]
  result, excluded = split_development(rows, seed=91, fraction=0.5)
  assert excluded["protected_component_rows"] == 5
  seen = {row["utt_id"].split("::")[0] for cohort in result.values() for row in cohort}
  assert not (seen & {f"synthetic-{i}" for i in range(5)})
  assert {r["recording_cluster"] for r in result["calibration"]}.isdisjoint(
    r["recording_cluster"] for r in result["development"]
  )
  assert result == split_development(list(reversed(rows)), seed=91, fraction=0.5)[0]
  for row in result["calibration"] + result["development"]:
    assert "<unk>" not in row["reference"]


def test_deterministic_grid_and_budgeted_search():
  space = {"blank_bias": [-0.5, 0.0], "temperature": [0.5, 1.0, 2.0]}
  full = grid_candidates(space, seed=0, budget=None)
  sampled = grid_candidates(space, seed=14, budget=3)
  assert len(full) == 6 and len(sampled) == 3
  assert all(item in full for item in sampled)
  assert sampled == grid_candidates(
    dict(reversed(list(space.items()))), seed=14, budget=3
  )
  with pytest.raises(ValueError, match="positive"):
    grid_candidates(space, seed=0, budget=0)


@pytest.mark.parametrize("method", ["concat", "scalar", "gated"])
@pytest.mark.parametrize(
  "layers",
  [
    ("final",),
    ("frontend", "final"),
    ("12", "final"),
    ("frontend", "12", "final"),
    ("frontend", "4", "8", "12", "final"),
  ],
)
def test_representation_fusion_masks_shapes_parameters_gradients_memory(method, layers):
  dims = {layer: i + 4 for i, layer in enumerate(layers)}
  representations = {
    name: torch.randn(2, 3, dim, requires_grad=True) for name, dim in dims.items()
  }
  mask = torch.tensor([[True, True, False], [True, False, False]])
  fusion = RepresentationFusion(dims, 6, method=method)
  result = fusion(representations, mask)
  assert result.shape == (2, 3, 6)
  assert result[~mask].count_nonzero() == 0
  result.square().sum().backward()
  assert all(value.grad is None for value in representations.values())
  assert fusion.trainable_parameters == sum(
    parameter.numel() for parameter in fusion.parameters()
  )
  estimate = fusion.estimated_activation_bytes(2, 3)
  assert estimate >= result.numel() * result.element_size()
  frame_times = torch.arange(3).repeat(2, 1).float() * 0.02
  timestamps = dict.fromkeys(layers, frame_times)
  torch.testing.assert_close(
    fusion(representations, mask, frame_timestamps=timestamps), result
  )
  if len(layers) > 1:
    timestamps[layers[-1]] = frame_times + 0.01
    with pytest.raises(ValueError, match="common grid"):
      fusion(representations, mask, frame_timestamps=timestamps)
  assert fusion.estimated_activation_bytes(2, 6) == 2 * estimate
  flowing = RepresentationFusion(dims, 6, method=method, detach_inputs=False)
  flowing(representations, mask).square().sum().backward()
  assert all(
    value.grad is not None and value.grad[~mask].count_nonzero() == 0
    for value in representations.values()
  )


def test_logit_cache_resume_checksums_and_budget(tmp_path):
  identify = {"source": "fixture"}
  root = tmp_path / "cache"
  cache = LogitCache(root, identity=identify)
  logits = {"final": np.arange(12, dtype=np.float32).reshape(3, 4)}
  metadata = {"original_sample_rate": 16000}
  data = {
    "valid_mask": np.ones(3, dtype=bool),
    "timestamps": np.arange(3),
    "metadata": metadata,
  }
  path = cache.write("u", logits, **data)
  first = path.stat().st_mtime_ns
  reopened = LogitCache(root, identity=identify)
  reopened.write("u", logits, **data)
  assert path.stat().st_mtime_ns == first
  np.testing.assert_array_equal(reopened.read("u")[0]["final"], logits["final"])
  with path.open("ab") as handle:
    handle.write(b"corrupt")
  assert not reopened.has_valid("u")
  with pytest.raises(CacheError, match="corrupt"):
    reopened.read("u")
  reopened.write("u", logits, **data)
  assert reopened.has_valid("u")
  with pytest.raises(CacheError, match="identity"):
    LogitCache(root, identity={"source": "different"})
  with pytest.raises(CacheError, match="storage limit"):
    LogitCache(tmp_path / "limited", identity=identify, maximum_bytes=1).write(
      "u",
      logits,
      **data,
    )
  with pytest.raises(CacheError, match="free-space"):
    LogitCache(tmp_path / "free", identity=identify, minimum_free_bytes=2**63).write(
      "u",
      logits,
      **data,
    )
  assert estimate_logit_storage([60], 4, 4, 0.02, "float16") < estimate_logit_storage(
    [60],
    4,
    4,
    0.02,
    "float32",
  )


class MockFrontend(nn.Module):
  normalize_audio = True

  def __init__(self):
    super().__init__()
    self.layers = nn.ModuleList([nn.Conv1d(1, 4, kernel_size=4, stride=2)])
    # The real wrapper reads scalar kernel/stride metadata on its CNN blocks.
    self.layers[0].kernel_size = 4
    self.layers[0].stride = 2

  def forward(self, waveform):
    centered = waveform - waveform.mean(-1, keepdim=True)
    samples = centered.unfold(-1, 4, 2)
    return samples, None


class HookedMock(nn.Module):
  def __init__(self):
    super().__init__()
    self.config = SimpleNamespace(
      interctc_layer_idx=[4, 8, 12], interctc_use_conditioning=True
    )
    self.model = SimpleNamespace(
      frontend=MockFrontend(),
      encoder=SimpleNamespace(
        encoders=nn.ModuleList([nn.Identity() for _ in range(12)]),
        after_norm=nn.LayerNorm(4),
        interctc_use_conditioning=True,
      ),
      ctc=SimpleNamespace(ctc_lo=nn.Linear(4, 4)),
      token_list=VOCAB,
      get_blank_id=lambda: 0,
      points_by_frames=lambda: 2,
      interctc_ctc_type="phone",
    )
    self.calls = 0

  def forward(self, input_values):
    self.calls += 1
    core = self.model
    values, _ = core.frontend(input_values)
    for number, block in enumerate(core.encoder.encoders, 1):
      values = block(values)
      if number in {4, 8, 12}:
        values = values + core.ctc.ctc_lo(values).softmax(-1)
    return SimpleNamespace(logits=core.ctc.ctc_lo(core.encoder.after_norm(values)))


def test_expanded_wrapper_one_conditioned_forward_and_safe_padding():
  recognizer = object.__new__(PhoneticXEUSRecognizer)
  recognizer._model = HookedMock()
  recognizer._vocabulary = VOCAB
  recognizer._device = "cpu"
  x = np.arange(11, dtype=np.float32)
  observed = recognizer.phase3_ctc_output(x)
  assert recognizer._model.calls == 1
  assert observed.valid_frames == 4
  assert set(observed.representations) == {"frontend", "4", "8", "12", "final"}
  assert set(observed.logits) == {"4", "8", "12", "final"}
  np.testing.assert_array_equal(observed.logits["final"], recognizer.frame_logits(x))
  padded = np.stack([np.r_[x, [999.0] * 3], np.r_[np.zeros(7), [999.0] * 7]])
  mask = np.arange(14) < np.array([[11], [7]])
  first, silent = recognizer.phase3_ctc_batch(padded, mask)
  np.testing.assert_array_equal(first.logits["final"], observed.logits["final"])
  assert silent.valid_frames == 2
  short = recognizer.phase3_ctc_output(x[:1])
  assert short.valid_frames == 0 and short.logits["final"].shape == (0, len(VOCAB))
  with pytest.raises(ValueError, match="right-padded"):
    recognizer.phase3_ctc_batch(padded, np.fliplr(mask))


def test_synthetic_workflow_smoke_resume_and_explicit_test_guard(tmp_path):
  command = [sys.executable, "-m", "src.phase3.workflow", "--output", str(tmp_path)]
  root = tmp_path / "smoke"
  subprocess.run(command + ["--dry-run"], check=True, capture_output=True)
  assert not root.exists()
  subprocess.run(command, check=True, capture_output=True)
  assert (root / "phase3_report.md").is_file()
  assert (root / "confidence.svg").is_file()
  selected = json.loads((root / "select.json").read_text())
  assert selected["partition"] == "calibration"
  summary = json.loads((root / "development.json").read_text())
  assert {"A0", "A8", "A9", "A10"} <= summary["development_results"].keys()
  assert summary["synthetic"]
  resumed = subprocess.run(
    command + ["--resume"], check=True, capture_output=True, text=True
  )
  assert set(json.loads(resumed.stdout)["stages"].values()) == {"resumed"}
  shard = next((root / "logits" / "shards").rglob("*.npz"))
  shard.write_bytes(b"broken")
  repaired = subprocess.run(
    command + ["--resume"], check=True, capture_output=True, text=True
  )
  assert '"extract": "completed"' in repaired.stdout
  extraction = json.loads((root / "extract.json").read_text())
  assert extraction["forward_calls_this_invocation"] == 1
  locked = subprocess.run(
    command + ["--stage", "locked_test"], capture_output=True, text=True
  )
  assert locked.returncode and "Supply a real recipe" in locked.stderr
  assert not (root / "locked_test.json").exists()


def _real_checkpoint(device):
  recognizer = PhoneticXEUSRecognizer.load(device=device, local_files_only=True)
  recognizer.verify_checkpoint()
  rng = np.random.default_rng(312)
  for samples in (
    np.zeros(1600, dtype=np.float32),
    rng.normal(0, 0.05, 4103).astype("float32"),
  ):
    observed = recognizer.phase3_ctc_output(samples)
    assert observed.metadata["interctc_conditioning_preserved"]
    np.testing.assert_array_equal(
      observed.logits["final"], recognizer.frame_logits(samples)
    )
    decoded = greedy_decode(
      observed.logits["final"], observed.vocabulary, observed.blank_id
    )
    upstream = recognizer.transcribe(samples)
    assert (decoded.raw_phones, decoded.processed_ipa) == (
      upstream.raw_phones,
      upstream.processed_ipa,
    )
  spec = recognizer.ctc_diagnostic_spec()
  assert (
    recognizer.phase3_ctc_output(
      np.zeros(
        spec["receptive_field_samples"] - 1,
        dtype=np.float32,
      )
    ).valid_frames
    == 0
  )


@pytest.mark.integration
@pytest.mark.skipif(
  os.getenv("ACOUSTICXEUS_RUN_PHASE3_CHECKPOINT") != "1",
  reason="requires the pinned checkpoint in the offline cache",
)
def test_phase3_real_checkpoint_cpu():
  _real_checkpoint("cpu")


@pytest.mark.integration
@pytest.mark.cuda
@pytest.mark.skipif(
  os.getenv("ACOUSTICXEUS_RUN_PHASE3_CUDA") != "1",
  reason="requires the pinned offline checkpoint and CUDA",
)
def test_phase3_real_checkpoint_cuda():
  _real_checkpoint("cuda")
