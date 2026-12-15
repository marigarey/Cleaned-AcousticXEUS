import json
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from src.inference.deployment import (
  InputRecord,
  Runner,
  SharedObservationCache,
  _phase3b_model,
  compare_results,
  discover_inputs,
  export_results,
  pack_phase3b,
  plan_chunks,
  transcribe_record,
)
from src.phase3b.model import Phase3BModel
from src.phase3c.inference import alternative_candidates


def test_discover_file_directory_recursive_and_manifest(tmp_path):
  audio = np.zeros(160, dtype=np.float32)
  one = tmp_path / "one.wav"
  nested = tmp_path / "nested"
  nested.mkdir()
  two = nested / "two.flac"
  sf.write(one, audio, 16000)
  sf.write(two, audio, 16000)
  assert [row.path for row in discover_inputs(one)] == [one.resolve()]
  assert [row.recording_id for row in discover_inputs(tmp_path)] == ["one.wav"]
  assert [row.recording_id for row in discover_inputs(tmp_path, recursive=True)] == [
    "nested/two.flac",
    "one.wav",
  ]
  manifest = tmp_path / "inputs.jsonl"
  manifest.write_text(
    json.dumps({"utt_id": "u", "audio_path": "one.wav", "speaker": "s"})
    + "\n",
    encoding="utf-8",
  )
  row = discover_inputs(manifest)[0]
  assert row.recording_id == "u"
  assert row.source["manifest_row"]["speaker"] == "s"


def test_chunk_plan_is_bounded_and_has_complete_nonoverlapping_ownership():
  chunks = plan_chunks(101, maximum_sec=30, context_sec=2, overlap_sec=3)
  assert all(chunk.end_sec - chunk.start_sec <= 30 for chunk in chunks)
  assert chunks[0].owner_start_sec == 0
  assert chunks[-1].owner_end_sec == 101
  assert all(
    left.owner_end_sec == pytest.approx(right.owner_start_sec)
    for left, right in zip(chunks, chunks[1:], strict=False)
  )
  with pytest.raises(ValueError, match="maximum_sec"):
    plan_chunks(100, maximum_sec=2, context_sec=1, overlap_sec=0)


class _Recognizer:
  @staticmethod
  def verify_checkpoint():
    return "checkpoint"


class _Runner:
  def __init__(self):
    self.calls = 0
    self.context = {"kind": "fixture", "experiment": "x", "decoder": {}}
    self.path = None
    self.fingerprint = "bundle"
    self.device = "cpu"
    self.recognizer = _Recognizer()

  def window(self, samples, original, diagnostics):
    del samples, original, diagnostics
    events = (
      [{"token": "a", "start_sec": 1.8, "end_sec": 2.1, "confidence": 0.7}]
      if self.calls == 0
      else [{"token": "a", "start_sec": 0.5, "end_sec": 0.7, "confidence": 0.8}]
    )
    self.calls += 1
    return {
      "emissions": events,
      "valid_frames": 10,
      "decoder": "greedy",
    }


def test_boundary_stitching_preserves_legitimate_repeated_phone(tmp_path):
  path = tmp_path / "long.wav"
  sf.write(path, np.zeros(4 * 16000, dtype=np.float32), 16000)
  result = transcribe_record(
    _Runner(),
    InputRecord("long", path, {}),
    maximum_chunk_sec=3,
    context_sec=0.5,
    overlap_sec=0,
    normalize=False,
    diagnostics=False,
  )
  assert result["phones"] == ["a", "a"]
  assert result["phone_intervals"][0]["chunk_index"] == 0
  assert result["phone_intervals"][1]["chunk_index"] == 1


def test_exports_and_comparison_are_explicit(tmp_path):
  row = {
    "recording_id": "r",
    "source_path": "a.wav",
    "ipa": "a",
    "phones": ["a"],
    "runtime": {},
    "error": None,
  }
  for extension in ("json", "jsonl", "csv", "txt"):
    target = tmp_path / f"result.{extension}"
    export_results(target, [row], extension)
    assert target.read_text(encoding="utf-8")
  comparison = compare_results(
    {"a": {**row, "phones": ["a"]}, "b": {**row, "phones": ["n"]}}
  )
  assert comparison["pairwise"][0]["phone_edit_distance"] == 1
  assert "not evidence" in comparison["pairwise"][0]["warning"]


def test_alternative_candidates_exclude_emitted_phone_and_ctc_blank():
  alternatives = alternative_candidates(
    np.array([0.8, 0.15, 0.05]), ("<blank>", "a", "n"), 0, 1
  )
  assert alternatives == [{"token": "n", "posterior": 0.05}]


def test_phase3b_pack_is_self_contained_and_strictly_reloadable(tmp_path):
  run = tmp_path / "run"
  checkpoint = run / "B2" / "checkpoints" / "best.pt"
  checkpoint.parent.mkdir(parents=True)
  model = Phase3BModel({"12": 4}, 3, 2, dropout=0.1)
  torch.save(
    {
      "model": model.state_dict(),
      "metadata": model.checkpoint_metadata(),
      "vocabulary": ["<blank>", "a"],
      "blank_id": 0,
    },
    checkpoint,
  )
  (run / "select.json").write_text(
    json.dumps(
      {"experiments": {"B2": {"status": "trained", "checkpoint": str(checkpoint)}}}
    ),
    encoding="utf-8",
  )
  (run / "estimate.json").write_text(
    json.dumps({"checkpoint_sha256": "backbone"}), encoding="utf-8"
  )
  (run / "calibrate.json").write_text(
    json.dumps(
      {"experiments": {"B2": {"selected": {"decoder": "greedy"}}}}
    ),
    encoding="utf-8",
  )
  bundle_path = tmp_path / "B2.pt"
  pack_phase3b(run, "B2", bundle_path, "configs/phase3b/workflow.toml")
  bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
  restored = _phase3b_model(bundle, "cpu")
  for expected, actual in zip(
    model.state_dict().values(), restored.state_dict().values(), strict=True
  ):
    torch.testing.assert_close(expected, actual)
  assert bundle["context"]["source"]["checkpoint_sha256"]


def test_shared_observation_cache_reuses_backbone_by_exact_samples():
  class Recognizer:
    def __init__(self):
      self.calls = 0

    def phase3_ctc_output(self, samples, **options):
      self.calls += 1
      return (samples.copy(), options)

  recognizer = Recognizer()
  cache = SharedObservationCache(recognizer)
  samples = np.arange(20, dtype=np.float32)
  first = cache(samples, representations=("12",), heads=("final",))
  second = cache(samples.copy(), representations=("final",), heads=("12",))
  assert first is second
  assert recognizer.calls == 1


def test_shared_observation_cache_is_bounded_and_evicts_lru():
  class Recognizer:
    def __init__(self):
      self.calls = 0

    def phase3_ctc_output(self, samples, **options):
      del options
      self.calls += 1
      return samples.copy()

  recognizer = Recognizer()
  cache = SharedObservationCache(recognizer, maximum_entries=2)
  samples = [np.full(4, value, dtype=np.float32) for value in range(3)]
  for value in samples:
    cache(value)
  assert len(cache.values) == 2
  cache(samples[1])
  assert recognizer.calls == 3
  cache(samples[0])
  assert recognizer.calls == 4
  assert len(cache.values) == 2
  with pytest.raises(ValueError, match="at least one"):
    SharedObservationCache(recognizer, maximum_entries=0)


@pytest.mark.integration
@pytest.mark.skipif(
  not all(
    os.environ.get(name)
    for name in (
      "ACOUSTICXEUS_DEPLOYMENT_BUNDLE",
      "ACOUSTICXEUS_DEPLOYMENT_AUDIO",
      "ACOUSTICXEUS_DEPLOYMENT_EXPECTED",
    )
  ),
  reason="requires an existing bundle, its exact evaluation audio, and prediction",
)
def test_real_bundle_reproduces_saved_prediction():
  bundle = os.environ["ACOUSTICXEUS_DEPLOYMENT_BUNDLE"]
  audio = Path(os.environ["ACOUSTICXEUS_DEPLOYMENT_AUDIO"])
  expected = json.loads(
    Path(os.environ["ACOUSTICXEUS_DEPLOYMENT_EXPECTED"]).read_text(encoding="utf-8")
  )
  runner = Runner(bundle, os.environ.get("ACOUSTICXEUS_DEVICE", "cpu"), None)
  result = transcribe_record(
    runner,
    InputRecord(expected.get("recording_id", audio.stem), audio, {}),
    maximum_chunk_sec=max(30.0, float(expected["audio_duration_sec"]) + 1),
    context_sec=1.0,
    overlap_sec=0.5,
    normalize=False,
    diagnostics=False,
  )
  assert result["phones"] == expected["phones"]
