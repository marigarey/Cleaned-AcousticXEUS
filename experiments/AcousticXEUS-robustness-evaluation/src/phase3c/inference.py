"""Arbitrary WAV/FLAC inference and deployment bundles."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import softmax

from src.artifacts import sha256_json
from src.audio import load_audio
from src.diagnostics.ctc_context import Emission, greedy_runs
from src.models.phoneticxeus import PhoneticXEUSRecognizer
from src.phase3.calibration import Calibration, calibrate_logits
from src.phase3.decoding import greedy_decode, prefix_beam_decode
from src.phase3.experiments import Experiment
from src.phase3b.references import fused_frame_log_probabilities
from src.phase3b.targets import ArticulatorySchema
from src.phase3b.training import save_checkpoint

from .acoustic import Config, extract
from .alignment import align
from .model import ConditionedModel, _sync
from .normalization import transform


def alternative_candidates(mean, vocabulary, blank, token, limit=3):
  """Return phone alternatives, excluding the emitted token and CTC blank."""
  if mean is None:
    return []
  return [
    {"token": vocabulary[index], "posterior": float(mean[index])}
    for index in np.argsort(-mean, kind="stable")
    if index not in {token, blank}
  ][:limit]


def phone_times(logits, ids, vocabulary, blank, centers, stride, duration):
  """Estimate beam timestamps by the best CTC alignment to its decoded sequence."""
  if not ids:
    return []
  states = np.full(2 * len(ids) + 1, blank, dtype=int)
  states[1::2] = ids
  scores = np.full(len(states), -np.inf)
  scores[0] = 0
  trace = np.zeros((len(logits), len(states)), dtype=np.uint8)
  can_skip = np.r_[
    np.zeros(2, bool), (states[2:] != states[:-2]) & (states[2:] != blank)
  ]
  for index, frame in enumerate(logits):
    # A path score uses the same per-frame normalizing constant for all paths.
    candidates = np.stack(
      (
        scores,
        np.r_[-np.inf, scores[:-1]],
        np.where(can_skip, np.r_[-np.inf, -np.inf, scores[:-2]], -np.inf),
      )
    )
    trace[index] = candidates.argmax(axis=0)
    scores = candidates.max(axis=0) + frame[states]
  cursor = len(states) - 2 + int(scores[-1] > scores[-2])
  if not np.isfinite(scores[cursor]):
    raise ValueError("Decoded sequence does not have a feasible CTC alignment")
  bounds = np.full((len(ids), 2), -1)
  for frame in range(len(logits) - 1, -1, -1):
    if cursor % 2:
      token = cursor // 2
      if bounds[token, 1] < 0:
        bounds[token, 1] = frame
      bounds[token, 0] = frame
    cursor -= int(trace[frame, cursor])
  return [
    Emission(
      vocabulary[token],
      max(0.0, float(centers[first] - stride / 2)),
      min(duration, float(centers[last] + stride / 2)),
    )
    for token, (first, last) in zip(ids, bounds, strict=True)
  ]


@torch.inference_mode()
def recognize(
  samples,
  recognizer,
  model,
  *,
  config,
  alignment,
  stats,
  device="cpu",
  decoder=None,
  a7=None,
  diagnostics=False,
  observe=None,
  original=None,
  evaluation_record=None,
  evaluation_seed=None,
):
  """Run both branches on an aligned grid without training-only inputs."""
  started = perf_counter()
  observe = observe or recognizer.phase3_ctc_output
  result = observe(
    samples,
    representations=tuple(model.input_dims),
    heads=a7.heads if a7 else ("final",),
  )
  field = result.receptive_field_samples / result.sample_rate
  stride = result.stride_samples / result.sample_rate
  vocabulary, blank = result.vocabulary, result.blank_id
  times, valid = result.frame_timestamps_sec, result.valid_mask
  mask = torch.from_numpy(valid)[None].to(device)
  input_features = {
    name: torch.from_numpy(result.representations[name])[None].to(device)
    for name in model.input_dims
  }
  timestamps = torch.from_numpy(times)[None].to(device)
  base = (
    fused_frame_log_probabilities(result.logits, valid, a7, blank)
    if a7
    else result.logits["final"]
  )
  neural_seconds = perf_counter() - started
  acoustic = None
  track = None
  if getattr(model, "acoustic_encoder", None) is not None:
    origin = 0.0
    centers = times
    speaker = None
    if evaluation_record is not None:
      record = evaluation_record
      native_rate = record["source_sample_rate"]
      origin = (record.get("native_crop") or (0, 0))[0] / native_rate
      original = {
        "sample_rate": native_rate,
        "crop_samples": record.get("native_crop"),
        "audio_sha256": record.get("audio_sha256"),
      }
      centers = (
        np.arange(len(times)) * result.stride_samples / result.sample_rate
        + field / 2
        + origin
      )
      if record.get("speaker_reliable"):
        speaker = record.get("speaker_id")
    raw = extract(samples, result.sample_rate, config, offset=origin, original=original)
    track = align(raw, centers, valid, method=alignment, receptive_field_sec=field)
    values = transform(
      track, model.acoustic_spec["normalization"], stats, speaker=speaker
    )
    valid_features, reliability = track.valid, track.reliability
    if model.acoustic_spec.get("shuffle"):
      if evaluation_record is None:
        order = np.random.default_rng(0).permutation(len(values))
      else:
        if evaluation_seed is None:
          raise ValueError("Shuffled evaluation requires the original Phase 3C seed")
        seed = int(sha256_json([evaluation_seed, evaluation_record["utt_id"]])[:16], 16)
        indices = np.flatnonzero(track.frame_valid)
        order = np.arange(len(values))
        order[indices] = np.random.default_rng(seed).permutation(indices)
      values, valid_features, reliability = (
        values[order],
        valid_features[order],
        reliability[order],
      )
    acoustic = tuple(
      torch.from_numpy(array)[None].to(device)
      for array in (values, valid_features, reliability)
    )
  _sync(mask)
  head_start = perf_counter()
  output = (
    model(
      input_features,
      mask,
      timestamps=dict.fromkeys(input_features, timestamps),
      pretrained_logits=torch.from_numpy(base)[None].to(device),
      **({"acoustic": acoustic} if acoustic is not None else {}),
    )
    if valid.any()
    else {}
  )
  logits = (
    output["ipa_logits"][0][mask[0]].cpu().numpy()
    if valid.any()
    else np.empty((0, len(vocabulary)), dtype=np.float32)
  )
  head_seconds = perf_counter() - head_start
  decode_start = perf_counter()
  decoder = decoder or {}
  logits = calibrate_logits(
    logits,
    blank,
    Calibration(
      **{
        name: decoder[name]
        for name in Calibration.__dataclass_fields__
        if name in decoder
      }
    ),
  )
  if decoder.get("decoder") == "beam":
    decoded = prefix_beam_decode(
      logits,
      vocabulary,
      blank,
      beam_width=decoder["beam_width"],
      token_prune=decoder.get("token_prune"),
    )
    emissions = phone_times(
      logits,
      decoded.token_ids,
      vocabulary,
      blank,
      times[valid],
      stride,
      len(samples) / result.sample_rate,
    )
  else:
    decoded = greedy_decode(logits, vocabulary, blank)
    emissions = greedy_runs(
      np.asarray(decoded.frame_token_ids, dtype=int),
      times[valid],
      vocabulary,
      blank,
      stride,
      len(samples) / result.sample_rate,
    )
  gates = output.get("acoustic_gates", {})
  probabilities = softmax(logits, axis=-1) if len(logits) else logits
  enriched = []
  for emission in emissions:
    token = vocabulary.index(emission.token)
    covered = (times[valid] >= emission.start_sec) & (times[valid] <= emission.end_sec)
    confidence = (
      float(probabilities[covered, token].mean()) if covered.any() else None
    )
    mean = probabilities[covered].mean(axis=0) if covered.any() else None
    alternatives = alternative_candidates(mean, vocabulary, blank, token)
    enriched.append(
      {
        **asdict(emission),
        "confidence": confidence,
        "confidence_type": "ctc_posterior_not_calibrated_correctness",
        "interval_type": "estimated_ctc_alignment",
        "alternative_candidates": alternatives,
      }
    )
  report = {
    "ipa": decoded.processed_ipa,
    "phones": list(decoded.tokens),
    "emissions": enriched,
    "decoder": decoder.get("decoder", "greedy"),
    "valid_frames": int(valid.sum()),
    "duration_sec": len(samples) / result.sample_rate,
    "acoustic_quality": {},
    "timing": {
      "neural_seconds": neural_seconds,
      "acoustic_extraction_seconds": 0
      if track is None
      else track.metadata["extraction_seconds"],
      "alignment_seconds": 0 if track is None else track.metadata["alignment_seconds"],
      "encoder_seconds": output.get("encoder_seconds", 0),
      "fusion_seconds": output.get("fusion_seconds", 0),
      "head_path_seconds": head_seconds,
      "decoding_seconds": perf_counter() - decode_start,
      "end_to_end_seconds": perf_counter() - started,
    },
  }
  if track is not None:
    col = 0
    for group, names in track.groups.items():
      columns = slice(col, col + len(names))
      evidence = track.valid[:, columns]
      report["acoustic_quality"][group] = {
        "valid_fraction": float(evidence.mean()) if evidence.size else 0.0,
        "mean_reliability": float(track.reliability[:, columns][evidence].mean())
        if evidence.any()
        else None,
        "mean_gate": float(gates[group][0][mask[0]].mean()) if group in gates else None,
      }
      col += len(names)
  if diagnostics:
    report["frames"] = {
      "times_sec": times.tolist(),
      "valid": valid.tolist(),
      "logits_valid_frames": logits.tolist(),
    }
    if track is not None:
      report["features"] = {
        "names": track.names,
        "raw_aligned_values": np.where(track.valid, track.values, 0).tolist(),
        "status": track.status.tolist(),
        "reliability": track.reliability.tolist(),
      }
  return report


def pack(run, experiment, output):
  run = Path(run)
  selected = json.loads((run / "select.json").read_text())["experiments"][experiment]
  path = Path(selected["checkpoint"])
  payload = torch.load(path, map_location="cpu", weights_only=False)
  context = json.loads((run / "deployment.json").read_text())
  calibration = json.loads((run / "calibrate.json").read_text())["experiments"][
    experiment
  ]["selected"]
  context = {
    **context,
    "evaluation_seed": payload.get("seed"),
    "decoder": calibration,
    "a7": context["a7"] if experiment in context["a7_experiments"] else None,
  }
  save_checkpoint(
    output,
    {
      "context": context,
      "model": payload["model"],
      "metadata": payload["metadata"],
      "vocabulary": payload["vocabulary"],
      "blank_id": payload["blank_id"],
    },
  )


def load_bundle(path, device):
  bundle = torch.load(path, map_location="cpu", weights_only=True)
  metadata = bundle["metadata"]
  model = ConditionedModel(
    metadata["input_dims"],
    metadata["projection_dim"],
    len(bundle["vocabulary"]),
    articulatory_schema=ArticulatorySchema.from_dict(metadata["articulatory_schema"]),
    boundary=metadata["boundary"],
    head_strategy=metadata["head_strategy"],
    residual_scale=metadata["residual_scale"],
    **metadata["neural_constructor"],
  )
  model.add_acoustics(
    metadata["acoustic_schema"],
    metadata["acoustic_spec"],
    metadata["acoustic_settings"],
  )
  if metadata["capacity_width"] is not None:
    width = model.ipa_head.in_features
    model.match_capacity(width + (2 * width + 1) * metadata["capacity_width"])
  model.load_state_dict(bundle["model"], strict=True)
  return bundle, model.to(device).eval()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  packer = commands.add_parser("pack")
  packer.add_argument("--run", required=True)
  packer.add_argument("--experiment", required=True)
  packer.add_argument("--output", required=True)
  transcribe = commands.add_parser("transcribe")
  transcribe.add_argument("audio")
  transcribe.add_argument("--bundle", required=True)
  transcribe.add_argument("--device", default="cpu")
  transcribe.add_argument("--cache-dir")
  transcribe.add_argument("--greedy", action="store_true")
  transcribe.add_argument("--diagnostics", action="store_true")
  args = parser.parse_args()
  if args.command == "pack":
    pack(args.run, args.experiment, args.output)
    return
  bundle, model = load_bundle(args.bundle, args.device)
  ctx = bundle["context"]
  if ctx["synthetic"]:
    raise ValueError(
      "Arbitrary-audio inference requires a pinned-backbone Phase 3C bundle"
    )
  recognizer = PhoneticXEUSRecognizer.load(
    device=args.device, cache_dir=args.cache_dir, local_files_only=True
  )
  if (
    recognizer.verify_checkpoint() != ctx["checkpoint_sha256"]
    or list(recognizer.vocabulary) != bundle["vocabulary"]
    or recognizer.ctc_diagnostic_spec()["blank_id"] != bundle["blank_id"]
  ):
    raise ValueError("Deployment bundle and pinned recognizer are incompatible")
  recognizer._model.requires_grad_(False).eval()
  audio = load_audio(args.audio)
  report = recognize(
    audio.samples,
    recognizer,
    model,
    config=Config(**ctx["acoustic_config"]),
    alignment=ctx["alignment"],
    stats=ctx["normalization"],
    device=args.device,
    decoder={} if args.greedy else ctx["decoder"],
    a7=Experiment.from_dict(ctx["a7"]) if ctx["a7"] else None,
    diagnostics=args.diagnostics,
    original={
      "sample_rate": audio.original_sample_rate,
      "frames": audio.original_frames,
      "channels": audio.original_channels,
    },
  )
  print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
  main()
