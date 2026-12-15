"""Matched robustness and component-level runtime measurements."""

import resource
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.artifacts import sha256_json
from src.phase3b.data import collate_sequences, forward_batch
from src.phase3b.evaluation import _to_device
from src.robustness.perturbations import perturb

from .evaluation import paired, score_tokens, summarize
from .inference import recognize


def _live(workflow, recognizer, name, model, samples, *, purpose):
  return recognize(
    samples,
    recognizer,
    model,
    config=workflow.acoustic_config,
    alignment=workflow.alignment,
    stats=workflow._current_stats,
    device=workflow.device,
    decoder=None,
    a7=workflow._a7(name),
    observe=lambda audio, **kw: workflow._observe(
      recognizer, audio, purpose=purpose, **kw
    ),
  )


def robustness(workflow):
  settings = workflow.config.get("robustness", {})
  if workflow.synthetic or not settings.get("enabled"):
    return {"status": "synthetic_fixture" if workflow.synthetic else "disabled"}
  names = workflow._trained()
  if "C0" not in names:
    raise ValueError("Phase 3C robustness requires a matched C0 model")
  recognizer = workflow._frozen_recognizer()
  records = [row for row in workflow._records() if row["partition"] == "development"][
    : int(settings.get("maximum_examples", 50))
  ]
  if not records:
    raise ValueError("Robustness requires independent development recordings")
  conditions = settings["conditions"]
  scores = {}
  qualities = {}
  policies = {}
  for name in names:
    model = workflow._load_model(name).to(workflow.device).eval()
    scores[name] = defaultdict(list)
    qualities[name] = defaultdict(lambda: defaultdict(list))
    for row in records:
      clean = workflow._samples(row)
      for condition in ("clean", *conditions):
        waveform = clean
        if condition != "clean":
          kind, strength = condition.split("=")
          variant = perturb(
            clean,
            16000,
            kind,
            float(strength),
            seed=int(sha256_json([workflow.seed, row["utt_id"], condition])[:8], 16),
          )
          waveform = variant.samples
          policies[condition] = {
            "reference_policy": variant.reference_policy,
            "may_change_phones": variant.may_cross_phonetic_boundary,
            "method": variant.method,
          }
        result = _live(
          workflow, recognizer, name, model, waveform, purpose="acoustic_robustness"
        )
        scores[name][condition].append(
          {
            **score_tokens(row["reference"], result["phones"]),
            "utt_id": row["utt_id"],
            "recording_cluster": row["recording_cluster"],
          }
        )
        for group, value in result["acoustic_quality"].items():
          if value["mean_reliability"] is not None:
            qualities[name][condition][group].append(value["mean_reliability"])

  repeats = workflow.mode_settings.get("bootstrap_repetitions", 200)
  results = {}
  for name in names:
    results[name] = {}
    for condition in conditions:
      clean = scores[name]["clean"]
      changed = scores[name][condition]
      difference = paired(changed, clean, repetitions=repeats, seed=workflow.seed)
      base = paired(
        scores["C0"][condition],
        scores["C0"]["clean"],
        repetitions=repeats,
        seed=workflow.seed,
      )
      matched = {
        row["utt_id"]
        for row in changed
        if row["fed"] is not None and row["reference_phone_count"] > 0
      }
      for rows in (clean, scores["C0"][condition], scores["C0"]["clean"]):
        matched &= {row["utt_id"] for row in rows if row["fed"] is not None}

      def pfer(rows, matched_ids):
        subset = [row for row in rows if row["utt_id"] in matched_ids]
        phones = sum(row["reference_phone_count"] for row in subset)
        return 100 * sum(row["fed"] for row in subset) / phones

      pfer_relative = (
        pfer(changed, matched)
        - pfer(clean, matched)
        - (
          pfer(scores["C0"][condition], matched) - pfer(scores["C0"]["clean"], matched)
        )
        if matched
        else None
      )
      results[name][condition] = {
        "clean": summarize(clean),
        "perturbed": summarize(changed),
        "delta": difference,
        "per_degradation_minus_matched_neural_control_pp": (
          difference["per"]["difference"] - base["per"]["difference"]
        ),
        "pfer_degradation_minus_matched_neural_control_pp": pfer_relative,
        "four_way_feature_matched_examples": len(matched),
        "acoustic_reliability_delta": {
          group: float(np.mean(values) - np.mean(qualities[name]["clean"][group]))
          for group, values in qualities[name][condition].items()
          if qualities[name]["clean"][group]
        },
      }
  return {
    "status": "completed",
    "decoder": "uncalibrated_greedy",
    "examples": len(records),
    "conditions": policies,
    "results": results,
  }


def profile(workflow):
  from .workflow import _json

  cuda = workflow.device.startswith("cuda")
  stats = _json(workflow.root / "acoustic.json")
  recognizer = None if workflow.synthetic else workflow._frozen_recognizer()
  backbone = (
    0 if recognizer is None else sum(p.numel() for p in recognizer._model.parameters())
  )
  selection = _json(workflow.root / "select.json")["experiments"]
  results = {}
  for name in workflow._trained():
    model = workflow._load_model(name).to(workflow.device).eval()
    model.timed = True
    if cuda:
      torch.cuda.reset_peak_memory_stats(workflow.device)
    dataset = workflow._dataset("development", experiment=name)
    repetitions = int(workflow.mode_settings.get("profile_repetitions", 5))
    cached, live = [], []
    duration = 0.0
    with torch.inference_mode():
      for index, record in enumerate(dataset.records[:repetitions]):
        batch = _to_device(
          collate_sequences([dataset[index]], inference=True), workflow.device
        )
        if not batch["mask"].any():
          continue
        if cuda:
          torch.cuda.synchronize(workflow.device)
        start = perf_counter()
        output = forward_batch(model, batch)
        if cuda:
          torch.cuda.synchronize(workflow.device)
        cached.append(
          {
            "head_path_seconds": perf_counter() - start,
            "encoder_seconds": output.get("encoder_seconds", 0),
            "fusion_seconds": output.get("fusion_seconds", 0),
          }
        )
        if recognizer is not None:
          result = _live(
            workflow,
            recognizer,
            name,
            model,
            workflow._samples(record),
            purpose="acoustic_profile",
          )
          live.append(result["timing"])
          duration += result["duration_sec"]
    results[name] = {
      "cached_head_timings": cached,
      "live_audio_timings": live,
      "live_rtf": sum(row["end_to_end_seconds"] for row in live) / duration
      if duration
      else None,
      "trainable_parameters": model.trainable_parameters,
      "total_parameters_including_backbone": backbone
      + sum(p.numel() for p in model.parameters())
      if recognizer
      else None,
      "head_parameters": sum(p.numel() for p in model.parameters()),
      "checkpoint_bytes": Path(selection[name]["checkpoint"]).stat().st_size,
      "acoustic_cache_bytes": stats.get("compressed_cache_bytes", 0),
      "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
      * (1 if sys.platform == "darwin" else 1024),
      "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(workflow.device)
      if cuda
      else None,
      "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(workflow.device)
      if cuda
      else None,
    }
  return {
    "measurements": results,
    "synthetic": workflow.synthetic,
    "timing": "Cumulative RSS. Live timing includes preprocessing and decoding.",
  }
