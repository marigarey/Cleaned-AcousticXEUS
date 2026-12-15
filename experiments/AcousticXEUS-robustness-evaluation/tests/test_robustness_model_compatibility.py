"""Replay the historical evaluation contract with real deployment heads."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.inference.deployment import BUNDLE_SCHEMA, Runner, SharedObservationCache
from src.phase3.calibration import Calibration, calibrate_logits
from src.phase3.decoding import greedy_decode
from src.phase3b.data import CachedSequenceDataset, collate_sequences, forward_batch
from src.phase3b.evaluation import evaluate_model
from src.phase3b.experiments import select_experiments
from src.phase3b.model import Phase3BModel
from src.phase3c.acoustic import Config, extract, feature_groups
from src.phase3c.alignment import align
from src.phase3c.experiments import select
from src.phase3c.model import ConditionedModel
from src.phase3c.normalization import fit
from src.phase3c.workflow import AcousticDataset

VOCABULARY = ("<blank>", "a", "t")
SEED = 3301
DECODER = {"decoder": "beam", "temperature": 0.9, "blank_bias": -0.5, "beam_width": 8}


class FrozenBackbone:
  """Stand in for the large offline checkpoint while returning all cached layers."""

  vocabulary = VOCABULARY

  def __init__(self, observation):
    self._model = torch.nn.Identity()
    self.observation = observation

  def verify_checkpoint(self):
    return "pinned-backbone"

  def ctc_diagnostic_spec(self):
    return {"blank_id": 0}

  def phase3_ctc_output(self, _samples, **_options):
    return self.observation


@pytest.mark.parametrize(
  "name", ["B0", "B1", "B2", "B3", "B3-R-SPAN", "C0", "C5", "C7", "C-shuffled"]
)
def test_real_heads_match_historical_forward_and_decoders(name, tmp_path):
  rate = 16000
  seconds = np.arange(rate // 3) / rate
  samples = (0.4 * (1 - seconds) * np.sin(2 * np.pi * 200 * seconds)).astype(np.float32)
  stride, field = 320, 400
  frames = 1 + (len(samples) - field) // stride
  times = (np.arange(frames) * stride + field / 2) / rate
  rng = np.random.default_rng(55)
  result = SimpleNamespace(
    representations={
      key: rng.normal(size=(frames, 8)).astype(np.float32)
      for key in ("frontend", "4", "8", "12", "final")
    },
    logits={"final": rng.normal(size=(frames, len(VOCABULARY))).astype(np.float32)},
    valid_mask=np.ones(frames, dtype=bool),
    frame_timestamps_sec=times,
    vocabulary=VOCABULARY,
    blank_id=0,
    sample_rate=rate,
    receptive_field_samples=field,
    stride_samples=stride,
  )
  backbone = FrozenBackbone(result)
  cache = SharedObservationCache(backbone)
  record = {
    "utt_id": "known-span-example",
    "reference": ["a"],
    "cohort": "known_span",
    "source_sample_rate": 32000,
    "native_crop": [9600, 9600 + 2 * len(samples)],
    "speaker_id": "speaker",
    "speaker_reliable": True,
  }
  if name == "B0":
    runner = Runner("original", "cpu", None, recognizer=backbone, observe=cache)
    actual = runner.window(samples, {}, True, evaluation_record=record)
    expected = greedy_decode(result.logits["final"], VOCABULARY, 0)
    assert actual["phones"] == list(expected.tokens)
    return

  conditioned = name.startswith("C")
  spec = select_experiments(["B3" if conditioned else name])[
    "B3" if conditioned else name
  ]
  constructor = {"dropout": 0.0, "fusion_method": spec.fusion_method}
  model_class = ConditionedModel if conditioned else Phase3BModel
  model = model_class(
    dict.fromkeys(spec.representations, 8),
    12,
    len(VOCABULARY),
    head_strategy=spec.head_strategy,
    **constructor,
  ).eval()
  item = {
    "utt_id": record["utt_id"],
    "representations": {
      layer: result.representations[layer] for layer in model.input_dims
    },
    "valid_mask": result.valid_mask,
    "timestamps": times,
    "targets": {"original_final_logits": result.logits["final"]},
  }
  historical = CachedSequenceDataset(
    [record],
    SimpleNamespace(read=lambda _: item),
    VOCABULARY,
    0,
  )
  context = {
    "schema": BUNDLE_SCHEMA,
    "kind": "phase3c" if conditioned else "phase3b",
    "experiment": name,
    "checkpoint_sha256": "pinned-backbone",
    "evaluation_seed": SEED,
    "decoder": DECODER,
  }
  if conditioned:
    config = Config()
    groups = feature_groups(config)
    acoustic_spec = select([name], {}, continuation=False)[name]
    model.add_acoustics(groups, acoustic_spec, {"width": 6, "dropout": 0.0})
    origin = record["native_crop"][0] / record["source_sample_rate"]
    raw = extract(samples, rate, config, offset=origin)
    centers = np.arange(frames) * stride / rate + field / rate / 2 + origin
    aligned = align(
      raw, centers, result.valid_mask, method="linear", receptive_field_sec=field / rate
    )
    stats = fit([("training", "speaker", aligned)], names=aligned.names)
    history_source = historical
    historical = AcousticDataset(
      history_source, lambda _: (raw, aligned), acoustic_spec, stats, SEED
    )
    context.update(
      acoustic_config=asdict(config), alignment="linear", normalization=stats
    )

  path = tmp_path / f"{name}.pt"
  torch.save(
    {
      "context": context,
      "model": model.state_dict(),
      "metadata": {**model.checkpoint_metadata(), "neural_constructor": constructor},
      "vocabulary": list(VOCABULARY),
      "blank_id": 0,
    },
    path,
  )
  runner = Runner(str(path), "cpu", None, recognizer=backbone, observe=cache)
  historical_item = historical[0]
  seen = []

  def capture(_model, args, kwargs):
    seen.append((tuple(args[0]), kwargs.get("acoustic")))

  hook = runner.model.register_forward_pre_hook(capture, with_kwargs=True)
  try:
    for decoder in ({}, DECODER):
      runner.context["decoder"] = decoder
      actual = runner.window(samples, {}, True, evaluation_record=record)
      history = evaluate_model(
        model,
        [historical_item],
        VOCABULARY,
        0,
        beam_width=decoder.get("beam_width"),
        temperature=decoder.get("temperature", 1),
        blank_bias=decoder.get("blank_bias", 0),
      )
      assert actual["phones"] == history["rows"][0]["hypothesis_tokens"]
      with torch.inference_mode():
        logits = forward_batch(
          model, collate_sequences([historical_item], inference=True)
        )["ipa_logits"][0].numpy()
      np.testing.assert_array_equal(
        actual["frames"]["logits_valid_frames"],
        calibrate_logits(
          logits,
          0,
          Calibration(
            temperature=decoder.get("temperature", 1),
            blank_bias=decoder.get("blank_bias", 0),
          ),
        ),
      )
  finally:
    hook.remove()
  assert all(layers == tuple(model.input_dims) for layers, _ in seen)
  for _, acoustic in seen:
    if name in {"C5", "C7", "C-shuffled"}:
      for tensor, suffix in zip(
        acoustic, ("values", "valid", "reliability"), strict=True
      ):
        np.testing.assert_array_equal(
          tensor[0].numpy(), historical_item["targets"][f"acoustic_{suffix}"]
        )
    else:
      assert acoustic is None
