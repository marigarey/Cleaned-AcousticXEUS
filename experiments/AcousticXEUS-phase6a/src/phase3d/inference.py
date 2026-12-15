"""Waveform-only Phase 3D inference and auxiliary-head-free bundles."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.diagnostics.ctc_context import greedy_runs
from src.phase3.decoding import greedy_decode
from src.phase3b.references import fused_frame_log_probabilities
from src.phase3b.targets import ArticulatorySchema
from src.phase3b.training import save_checkpoint

from .model import Phase3DModel


def pack(checkpoint_path, destination, *, strip_acoustic_heads=True):
  checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
  metadata = dict(checkpoint["metadata"])
  state = checkpoint["model"]
  if strip_acoustic_heads:
    state = {
      name: value
      for name, value in state.items()
      if not name.startswith("acoustic_heads.")
    }
    metadata["acoustic_selected"] = []
  payload = {
    "format": "phase3d-waveform-only-v1",
    "model": state,
    "metadata": metadata,
    "vocabulary": checkpoint["vocabulary"],
    "blank_id": checkpoint["blank_id"],
    "requires_external_acoustic_extraction": False,
  }
  save_checkpoint(destination, payload)
  return Path(destination)


def load_bundle(path, device="cpu"):
  bundle = torch.load(path, map_location=device, weights_only=False)
  if bundle.get("format") != "phase3d-waveform-only-v1":
    raise ValueError("Unsupported Phase 3D deployment bundle")
  metadata = bundle["metadata"]
  model = Phase3DModel(
    metadata["input_dims"],
    metadata["projection_dim"],
    len(bundle["vocabulary"]),
    articulatory_schema=ArticulatorySchema.from_dict(
      metadata.get("articulatory_schema", {})
    ),
    boundary=metadata.get("boundary", False),
    head_strategy=metadata.get("head_strategy", "replacement"),
    residual_scale=metadata.get("residual_scale", 1.0),
    acoustic_groups=metadata.get("acoustic_schema", {}),
    acoustic_selected=(),
  )
  missing, unexpected = model.load_state_dict(bundle["model"], strict=False)
  if unexpected or any(not name.startswith("acoustic_heads.") for name in missing):
    raise ValueError("Deployment bundle model state is incompatible")
  return bundle, model.to(device).eval()


@torch.inference_mode()
def recognize(samples, recognizer, model, *, device="cpu", observe=None, a7=None):
  """Infer from waveform and the frozen neural backbone; no DSP side channel."""
  started = perf_counter()
  observe = observe or recognizer.phase3_ctc_output
  result = observe(
    samples,
    representations=tuple(model.input_dims),
    heads=a7.heads if a7 else ("final",),
  )
  mask = torch.from_numpy(result.valid_mask)[None].to(device)
  representations = {
    name: torch.from_numpy(value)[None].to(device)
    for name, value in result.representations.items()
  }
  timestamps = torch.from_numpy(result.frame_timestamps_sec)[None].to(device)
  logits = np.empty((0, len(result.vocabulary)), dtype=np.float32)
  if result.valid_mask.any():
    base = (
      fused_frame_log_probabilities(
        result.logits, result.valid_mask, a7, result.blank_id
      )
      if a7
      else result.logits["final"]
    )
    output = model(
      representations,
      mask,
      timestamps=dict.fromkeys(representations, timestamps),
      pretrained_logits=torch.from_numpy(base)[None].to(device),
    )
    logits = output["ipa_logits"][0][mask[0]].cpu().numpy()
  decoded = greedy_decode(logits, result.vocabulary, result.blank_id)
  stride = result.stride_samples / result.sample_rate
  duration = len(samples) / result.sample_rate
  emissions = greedy_runs(
    np.asarray(decoded.frame_token_ids, dtype=int),
    result.frame_timestamps_sec[result.valid_mask],
    result.vocabulary,
    result.blank_id,
    stride,
    duration,
  )
  report = {
    "ipa": decoded.processed_ipa,
    "phones": list(decoded.tokens),
    "emissions": [asdict(event) for event in emissions],
    "duration_sec": duration,
    "latency_sec": perf_counter() - started,
    "external_acoustic_extraction": False,
  }
  report["real_time_factor"] = report["latency_sec"] / duration if duration else None
  return report


@torch.inference_mode()
def assert_deployment_equivalence(model, representations, mask, **options):
  model.eval()
  deployed = model.deployment_copy().eval()
  expected = model(representations, mask, **options)
  actual = deployed(representations, mask, **options)
  assert_retained_predictions(expected, actual)
  return True


def assert_retained_predictions(expected, actual):
  if actual["acoustic_predictions"]:
    raise AssertionError("Deployment model still emits acoustic reconstruction")
  for name in ("ipa_logits", "boundary_logits"):
    if expected[name] is None:
      assert actual[name] is None
    else:
      torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)
  assert actual["articulatory_logits"].keys() == expected["articulatory_logits"].keys()
  for name in expected.get("articulatory_logits", {}):
    torch.testing.assert_close(
      actual["articulatory_logits"][name],
      expected["articulatory_logits"][name],
      rtol=0,
      atol=0,
    )
