"""Phase 3D runtime measurements and waveform robustness."""

import io
import resource
import sys
from time import perf_counter

import torch

from src.artifacts import atomic_write_text, sha256_json
from src.phase3b.data import collate_sequences, forward_batch
from src.phase3b.evaluation import _to_device
from src.phase3b.workflow import Workflow as Phase3BWorkflow
from src.phase3b.workflow import _json
from src.profiling.stats import summarize as timing_summary
from src.robustness.perturbations import perturb

from .evaluation import (
  boundary_event_metrics,
  paired,
  reconstruction_metrics,
  score_tokens,
  summarize,
)
from .inference import assert_retained_predictions, recognize

__all__ = [
  "boundary_event_metrics",
  "profile",
  "reconstruction_metrics",
  "robustness",
  "synthesis",
]


def _sync(device):
  device_type = torch.device(device).type
  if device_type == "cuda":
    torch.cuda.synchronize(device)
  elif device_type == "mps":
    torch.mps.synchronize()


def _reset_peak(device):
  _sync(device)
  if torch.device(device).type == "cuda":
    torch.cuda.reset_peak_memory_stats(device)


def _memory(device):
  cuda = torch.device(device).type == "cuda"
  return {
    "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    * (1 if sys.platform == "darwin" else 1024),
    "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device)
    if cuda
    else None,
    "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
  }


def _live(workflow, recognizer, name, model, samples, *, purpose):
  return recognize(
    samples,
    recognizer,
    model,
    device=workflow.device,
    a7=workflow._a7(name),
    observe=lambda audio, **kw: workflow._observe(
      recognizer, audio, purpose=purpose, **kw
    ),
  )


def _development_records(workflow, limit):
  if limit < 1:
    raise ValueError("Phase 3D reporting requires a positive sample limit")
  records = [row for row in workflow._records() if row["partition"] == "development"]
  if not records:
    raise ValueError("Phase 3D reporting requires development recordings")
  return records[:limit]


@torch.inference_mode()
def profile(workflow):
  device = workflow.device
  extraction = _json(workflow.root / "extract.json")
  limit = int(workflow.mode_settings.get("profile_repetitions", 5))
  records = _development_records(workflow, limit)
  names = workflow._trained()
  if not names:
    raise ValueError("Phase 3D profiling requires a selected checkpoint")
  measurements = {}
  for name in names:
    # The base dataset reads neural states and residual logits only.
    dataset = Phase3BWorkflow._dataset(workflow, "development", experiment=name)
    training = workflow._load_model(name).cpu().eval()
    deployment = training.deployment_copy().eval()
    training_parameters = sum(p.numel() for p in training.parameters())
    trainable_parameters = training.trainable_parameters
    deployment_parameters = sum(p.numel() for p in deployment.parameters())
    serialized = io.BytesIO()
    torch.save(
      {
        "format": "phase3d-waveform-only-v1",
        "model": deployment.state_dict(),
        "metadata": deployment.checkpoint_metadata(),
        "vocabulary": list(dataset.vocabulary),
        "blank_id": dataset.blank_id,
        "requires_external_acoustic_extraction": False,
      },
      serialized,
    )
    checkpoint = workflow._checkpoint_path(name)
    equivalence = None
    times = []
    duration = 0.0
    for index, record in enumerate(records):
      batch = collate_sequences([dataset[index]], inference=True)
      if batch["records"][0]["utt_id"] != record["utt_id"]:
        raise ValueError("Development dataset order differs from the profiling cohort")
      if not batch["mask"].any():
        continue
      if equivalence is None:
        expected = forward_batch(training, batch)
        assert_retained_predictions(expected, forward_batch(deployment, batch))
        equivalence = {
          "utterance_id": record["utt_id"],
          "valid_frames": int(batch["mask"].sum()),
          "ipa": True,
          "articulatory_heads": list(expected["articulatory_logits"]),
          "boundary": expected["boundary_logits"] is not None,
        }
        del expected, training
        deployment.to(device)
        _reset_peak(device)
      batch = _to_device(batch, device)
      _sync(device)
      start = perf_counter()
      forward_batch(deployment, batch)
      _sync(device)
      times.append(perf_counter() - start)
      duration += record["duration_sec"]
    if not times:
      raise ValueError(f"No valid development frames for {name} profiling")
    measurements[name] = {
      "training_parameters": training_parameters,
      "trainable_parameters": trainable_parameters,
      "deployment_parameters": deployment_parameters,
      "acoustic_head_parameters_removed": training_parameters - deployment_parameters,
      "training_checkpoint_bytes": checkpoint.stat().st_size,
      "deployment_checkpoint_bytes": serialized.tell(),
      "retained_prediction_equivalence": equivalence,
      "cached_representations": {
        "representation_storage": extraction["storage"],
        "latency": timing_summary(times),
        "samples_seconds": times,
        "real_time_factor": sum(times) / duration if duration else None,
        **_memory(device),
      },
      "live_audio": {"status": "unavailable_for_synthetic_representations"},
    }
    del deployment, batch
  if not workflow.synthetic:
    live_records = _development_records(
      workflow, int(workflow.mode_settings.get("live_profile_examples", limit))
    )
    recognizer = workflow._frozen_recognizer()
    if (
      workflow.checkpoint_sha256 != extraction["codec"]["identity"]["checkpoint_sha256"]
    ):
      raise ValueError("Live backbone checksum differs from the representation cache")
    backbone_parameters = sum(p.numel() for p in recognizer._model.parameters())
    for name in names:
      deployment = workflow._load_model(name).deployment_copy().to(device).eval()
      _reset_peak(device)
      times = []
      duration = 0.0
      for record in live_records:
        samples = workflow._samples(record)
        _sync(device)
        start = perf_counter()
        result = _live(
          workflow, recognizer, name, deployment, samples, purpose="profile"
        )
        _sync(device)
        times.append(perf_counter() - start)
        duration += result["duration_sec"]
      measurements[name]["live_audio"] = {
        "status": "completed",
        "latency": timing_summary(times),
        "samples_seconds": times,
        "real_time_factor": sum(times) / duration if duration else None,
        "frozen_backbone_parameters": backbone_parameters,
        "deployment_parameters_including_backbone": (
          backbone_parameters + measurements[name]["deployment_parameters"]
        ),
        **_memory(device),
      }
      del deployment
  return {
    "measurements": measurements,
    "device": device,
    "partition": "development",
    "external_acoustic_extraction": False,
    "timing_scope": (
      "Cached latency covers the adapter and retained heads. Live latency covers "
      "resampled waveform to decoded phones, excluding file I/O and source resampling. "
      "RSS is the process lifetime peak. CUDA peaks are reset for each measurement."
    ),
  }


def robustness(workflow):
  settings = workflow.config.get("robustness", {})
  if workflow.synthetic or not settings.get("enabled"):
    return {"status": "synthetic_fixture" if workflow.synthetic else "disabled"}
  names = workflow._trained()
  if not names:
    raise ValueError("Phase 3D robustness requires selected checkpoints")
  records = _development_records(workflow, int(settings.get("maximum_examples", 50)))
  recognizer = workflow._frozen_recognizer()
  results = {}
  policies = {}
  for name in names:
    deployment = workflow._load_model(name).deployment_copy().to(workflow.device).eval()
    scores = {condition: [] for condition in ("clean", *settings["conditions"])}
    for row in records:
      clean = workflow._samples(row)
      for condition in scores:
        waveform = clean
        if condition != "clean":
          kind, strength = condition.split("=", 1)
          seed = int(sha256_json([workflow.seed, row["utt_id"], condition])[:8], 16)
          variant = perturb(clean, 16000, kind, float(strength), seed=seed)
          waveform = variant.samples
          policies[condition] = {
            "reference_policy": variant.reference_policy,
            "may_change_phones": variant.may_cross_phonetic_boundary,
            "method": variant.method,
          }
        output = _live(
          workflow, recognizer, name, deployment, waveform, purpose="robustness"
        )
        scores[condition].append(
          {
            **score_tokens(row["reference"], output["phones"]),
            "utt_id": row["utt_id"],
            "recording_cluster": row["recording_cluster"],
          }
        )
    results[name] = {
      "clean": summarize(scores["clean"]),
      "conditions": {
        condition: {
          "perturbed": summarize(scores[condition]),
          "paired_delta": paired(
            scores[condition],
            scores["clean"],
            repetitions=workflow.mode_settings.get("bootstrap_repetitions", 200),
            seed=workflow.seed,
          ),
        }
        for condition in settings["conditions"]
      },
    }
  return {
    "status": "completed",
    "examples": len(records),
    "conditions": policies,
    "results": results,
  }


def synthesis(output, evaluation, measurements):
  def number(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"

  lines = [
    "# Phase 3D acoustic auxiliary supervision",
    "",
    f"Recognition scores use the saved {evaluation['partition']} evaluation.",
    "",
    "| Experiment | Micro PER (%) | PFER (%) | Trainable parameters | "
    "Deployment parameters | Cached RTF | Live RTF |",
    "|---|---:|---:|---:|---:|---:|---:|",
  ]
  for name, report in evaluation["primary_greedy_results"].items():
    micro = report["summary"]["micro"]
    profile = measurements.get(name, {})
    cached = profile.get("cached_representations", {})
    live = profile.get("live_audio", {})
    lines.append(
      f"| {name} | {number(micro['per'])} | {number(micro['pfer'])} | "
      f"{profile.get('trainable_parameters', '—')} | "
      f"{profile.get('deployment_parameters', '—')} | "
      f"{number(cached.get('real_time_factor'), 4)} | "
      f"{number(live.get('real_time_factor'), 4)} |"
    )
  lines.extend(
    [
      "",
      "Timing, memory, checkpoint sizes, and equivalence checks are in `profile.json`.",
    ]
  )
  atomic_write_text(output, "\n".join(lines) + "\n")
  return {"report": output.name}
