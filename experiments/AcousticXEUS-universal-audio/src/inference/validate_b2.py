"""Validate B2 deployment against completed development predictions on CPU or CUDA."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from src.artifacts import atomic_write_json, atomic_write_text, sha256_json
from src.config import file_sha256, load_toml
from src.diagnostics.context_audio import to_model_audio
from src.efficiency.equivalence import TOLERANCES, numerical_comparison
from src.evaluation.metrics import aggregate, token_metrics
from src.inference.deployment import InputRecord, Runner, _json, transcribe_record
from src.inference.execution import (
  VALIDATION_SCHEMA,
  _proof,
  fixed_compatibility,
  validation_identity,
)
from src.phase3.extraction import _audio


def development_cases(records, limit, seed):
  """Round-robin across supervision, duration, and distinct recording clusters."""
  groups = defaultdict(lambda: defaultdict(list))
  for row in records:
    if row["partition"] != "development":
      continue
    duration = row["duration_sec"]
    band = "short" if duration < 1 else "medium" if duration < 5 else "long"
    groups[(row["cohort"], band)][row["recording_cluster"]].append(row)
  if not groups or limit is not None and limit < len(groups):
    raise ValueError(
      "The sample limit must cover every available cohort/duration stratum"
    )
  queues = deque(
    deque(
      deque(sorted(rows, key=lambda r: sha256_json([seed, r["utt_id"]])))
      for _, rows in sorted(
        groups[key].items(), key=lambda item: sha256_json([seed, item[0]])
      )
    )
    for key in sorted(groups)
  )
  selected = []
  used = set()
  pending = []
  while queues:
    group = queues.popleft()
    cluster = group.popleft()
    row = cluster.popleft()
    if row["recording_cluster"] in used:
      pending.append(row)
    else:
      used.add(row["recording_cluster"])
      selected.append(row)
    if cluster:
      group.append(cluster)
    if group:
      queues.append(group)
  # Reserve a case from each stratum even when it shares a recording.
  mandatory = [
    min(
      (row for rows in clusters.values() for row in rows),
      key=lambda r: sha256_json([seed, r["utt_id"]]),
    )
    for _, clusters in sorted(groups.items())
  ]
  ordered = {row["utt_id"]: row for row in (*mandatory, *selected, *pending)}
  return list(ordered.values())[:limit]


def historical_cases(run, runner, limit, seed):
  if fixed_compatibility(runner.context, runner.model):
    raise ValueError(
      "Historical validation requires a compatible layer-12 replacement head"
    )
  state = _json(run / "workflow_state.json")
  files = {}
  for stage in ("prepare", "evaluate", "select", "calibrate", "estimate"):
    path = run / f"{stage}.json"
    digest = file_sha256(path)
    if state.get(stage, {}).get("sha256") != digest:
      raise ValueError(f"Historical Phase 3B receipt mismatch for {path}")
    files[stage] = digest
  experiment = runner.context["experiment"]
  selected = _json(run / "select.json")["experiments"][experiment]
  checkpoint = Path(selected["checkpoint"])
  if not checkpoint.is_file():
    checkpoint = run / experiment / "checkpoints" / checkpoint.name
  payload = _json(run / "evaluate.json")
  frozen = _json(run / "calibrate.json")["experiments"][experiment]["selected"]
  if (
    selected["status"] != "trained"
    or file_sha256(checkpoint) != runner.context["source"]["checkpoint_sha256"]
    or runner.context["decoder"] != frozen
    or runner.checkpoint != _json(run / "estimate.json")["checkpoint_sha256"]
    or payload["partition"] != "development"
  ):
    raise ValueError("Bundle or historical evaluation context does not match the run")
  # The original training file includes Python/NumPy RNG state. As with pack,
  # read this only from the trusted local experiment selected above.
  trained = torch.load(checkpoint, map_location="cpu", weights_only=False)
  if (
    trained["vocabulary"] != runner.bundle["vocabulary"]
    or trained["blank_id"] != runner.bundle["blank_id"]
    or any(
      runner.bundle["metadata"].get(key) != value
      for key, value in trained["metadata"].items()
    )
    or trained["model"].keys() != runner.bundle["model"].keys()
    or any(
      not torch.equal(value, runner.bundle["model"][name])
      for name, value in trained["model"].items()
    )
  ):
    raise ValueError("Bundle does not contain the historical trained head state")
  records = _json(run / "prepare.json")["records"]
  selected_records = development_cases(records, limit, seed)
  expected = {}
  for mode, key in (
    ("greedy", "primary_greedy_results"),
    ("frozen", "decoder_calibrated_results"),
  ):
    result = payload[key].get(experiment)
    if result is None and mode == "frozen":
      if frozen.get("decoder", "greedy") != "greedy" or any(
        frozen.get(name, default) != default
        for name, default in (
          ("blank_bias", 0),
          ("temperature", 1),
          ("nonblank_bias", 0),
          ("blank_odds_scale", 1),
        )
      ):
        raise ValueError("Nonidentity calibration has no saved predictions")
      result = payload["primary_greedy_results"][experiment]
    rows = result["rows"]
    index = {row["utt_id"]: row for row in rows}
    if len(index) != len(rows):
      raise ValueError("Duplicate IDs in historical predictions")
    for row in selected_records:
      saved = index[row["utt_id"]]
      if (
        saved["reference_tokens"] != row["reference"]
        or saved["cohort"] != row["cohort"]
        or saved["recording_cluster"] != row["recording_cluster"]
      ):
        raise ValueError(f"Historical cohort identity differs for {row['utt_id']}")
    expected[mode] = index
  return selected_records, expected, files


def compare_emissions(left, right, tolerance):
  fields = ("token", "chunk_index", "confidence_type", "interval_type")
  discrete = len(left) == len(right)
  errors = defaultdict(float)
  for a, b in zip(left, right, strict=False):
    discrete &= all(a.get(field) == b.get(field) for field in fields)
    aa, bb = a["alternative_candidates"], b["alternative_candidates"]
    discrete &= [item["token"] for item in aa] == [item["token"] for item in bb]
    for name in ("start_sec", "end_sec", "confidence"):
      x, y = a[name], b[name]
      if x is None or y is None:
        discrete &= x is y
      else:
        errors[name] = max(errors[name], abs(x - y))
    for x, y in zip(aa, bb, strict=False):
      errors["alternative_posterior"] = max(
        errors["alternative_posterior"], abs(x["posterior"] - y["posterior"])
      )
  return {
    "equivalent": bool(
      discrete and all(error <= tolerance for error in errors.values())
    ),
    "discrete_equal": bool(discrete),
    "max_absolute_difference": dict(errors),
  }


def compare_windows(full, fixed, tolerance):
  left, right = full["observation"], fixed["observation"]
  tensors = {
    "layer12": (left.representations["12"], right.representations["12"]),
    "trained_logits": (full["head_logits"], fixed["head_logits"]),
    "calibrated_scores": (full["calibrated_logits"], fixed["calibrated_logits"]),
  }
  checks = {
    key: numerical_comparison(a, b, **tolerance) for key, (a, b) in tensors.items()
  }
  checks.update(
    valid_mask={"equivalent": np.array_equal(left.valid_mask, right.valid_mask)},
    frame_timestamps={
      "equivalent": np.array_equal(
        left.frame_timestamps_sec, right.frame_timestamps_sec
      )
    },
    phones={"equivalent": full["phones"] == fixed["phones"]},
    executed_layers={
      "equivalent": tuple(right.metadata["executed_layers"]) == tuple(range(1, 13))
    },
    emissions=compare_emissions(
      full["emissions"], fixed["emissions"], tolerance["atol"]
    ),
  )
  return {
    "validated": all(check["equivalent"] for check in checks.values()),
    "checks": checks,
  }


def score_paths(rows, paths):
  scored = {
    path: [token_metrics(row["reference"], row[path]) for row in rows] for path in paths
  }
  supported = [
    index
    for index in range(len(rows))
    if all(scored[path][index]["fed"] is not None for path in paths)
  ]
  summary = {}
  for path, scores in scored.items():
    totals = aggregate(scores)
    feature = aggregate([scores[index] for index in supported])
    summary[path] = {
      "per": totals["micro"]["per"],
      "pfer": feature["micro"]["pfer"],
      "errors": sum(row["errors"] for row in scores),
      "reference_phones": totals["reference_phones"],
      "mutually_supported_examples": len(supported),
    }
  baseline = summary[paths[0]]
  for values in summary.values():
    for key in ("per", "pfer", "errors"):
      values[f"{key}_difference_from_{paths[0]}"] = (
        values[key] - baseline[key]
        if values[key] is not None and baseline[key] is not None
        else None
      )
  return summary


def window(runner, samples, mode):
  runner.decoder_mode = mode
  trace = {}
  runner.window(
    samples,
    {"sample_rate": 16000, "channels": 1, "frames": len(samples)},
    False,
    trace=trace,
  )
  return trace


def _span_with_context(row, seconds=0.25):
  with sf.SoundFile(row["audio_path"]) as handle:
    first, last = row["native_crop"]
    extra = round(seconds * handle.samplerate)
    start, end = max(first - extra, 0), min(last + extra, handle.frames)
    handle.seek(start)
    return to_model_audio(
      handle.read(end - start, dtype="float32", always_2d=True), handle.samplerate
    ), [(first - start) / handle.samplerate, (last - start) / handle.samplerate]


def validate(args):
  output = Path(args.output).resolve()
  run = Path(args.run).resolve()
  if output == run or run in output.parents:
    raise ValueError("Use an output directory outside the completed Phase 3B run")
  full = Runner(args.bundle, args.device, args.cache_dir)
  cases, expected, files = historical_cases(run, full, args.limit or None, args.seed)
  identity = validation_identity(full)
  lineage = {
    "identity": identity,
    "source_sha256": files,
    "membership_sha256": sha256_json(cases),
  }
  historical_path = output / "historical_equivalence.json"
  if args.resident_model_reduction:
    if args.stage != "fixed" or not args.fixed_validation:
      raise ValueError(
        "Resident validation requires --stage fixed and --fixed-validation"
      )
    _proof(full, args.fixed_validation)
    historical_path = Path(args.fixed_validation).with_name(
      "historical_equivalence.json"
    )
  if args.stage == "fixed":
    saved = _json(historical_path)
    if (
      any(saved.get(key) != value for key, value in lineage.items())
      or not saved["validated"]
    ):
      raise ValueError(
        "A matching passing historical equivalence run is required first"
      )
  fixed = None
  if args.stage == "fixed":
    fixed = Runner(
      args.bundle,
      args.device,
      args.cache_dir,
      recognizer=None if args.resident_model_reduction else full.recognizer,
      execution_mode="fixed",
      resident_model_reduction=args.resident_model_reduction,
      _validation_run=True,
    )
    if (
      args.resident_model_reduction
      and not fixed.execution["resident_model_reduction"]["effective"]
    ):
      raise ValueError(
        "Experimental resident validation requires a dedicated CUDA model"
      )
  rows = []
  tolerance = {"atol": args.atol, "rtol": args.rtol}
  for case in cases:
    samples = _audio(case)
    for mode in ("greedy", "frozen"):
      first = window(full, samples, mode)
      tokens = expected[mode][case["utt_id"]]["hypothesis_tokens"]
      row = {
        "utt_id": case["utt_id"],
        "cohort": case["cohort"],
        "mode": mode,
        "duration_sec": len(samples) / 16000,
        "reference": case["reference"],
        "historical": tokens,
        "full": first["phones"],
        "historical_match": tokens == first["phones"],
      }
      if fixed:
        second = window(fixed, samples, mode)
        row.update(fixed=second["phones"], **compare_windows(first, second, tolerance))
      rows.append(row)

  paths = ("historical", "full", "fixed") if fixed else ("historical", "full")
  scores = {
    mode: score_paths([row for row in rows if row["mode"] == mode], paths)
    for mode in ("greedy", "frozen")
  }
  historical_ok = all(row["historical_match"] for row in rows)
  if fixed is None:
    atomic_write_json(
      historical_path,
      {
        **lineage,
        "validated": historical_ok,
        "cases": len(cases),
        "metrics": scores,
        "failures": [row for row in rows if not row["historical_match"]],
      },
    )
    return historical_ok

  extras = []
  # Use the same historical crop contract for references, then separately exercise
  # deployment windows on uncut source audio and clips shorter than one CNN frame.
  short = _audio(min(cases, key=lambda row: row["duration_sec"]))
  field = full.recognizer.ctc_diagnostic_spec()["receptive_field_samples"]
  chosen = max(cases, key=lambda row: row["duration_sec"])
  chunk_path = (
    Path(args.chunk_input) if args.chunk_input else Path(chosen["audio_path"])
  )
  record = InputRecord("chunked", chunk_path, {})
  chunk_count = 0
  span = next((case for case in cases if case.get("native_crop")), None)
  for mode in ("greedy", "frozen"):
    extras.append(
      {
        "case": "below_receptive_field",
        "mode": mode,
        **compare_windows(
          window(full, short[: field - 1], mode),
          window(fixed, short[: field - 1], mode),
          tolerance,
        ),
      }
    )
    if span is not None:
      contextual_samples, bounds = _span_with_context(span)
      extras.append(
        {
          "case": "known_span_with_context",
          "mode": mode,
          "scored_span_sec": bounds,
          **compare_windows(
            window(full, contextual_samples, mode),
            window(fixed, contextual_samples, mode),
            tolerance,
          ),
        }
      )
    reports, traces = [], []
    maximum = min(args.chunk_seconds, chosen["duration_sec"] / 2)
    for runner in (full, fixed):
      runner.decoder_mode = mode
      trace = []
      reports.append(
        transcribe_record(
          runner,
          record,
          maximum_chunk_sec=maximum,
          context_sec=maximum / 8,
          overlap_sec=maximum / 8,
          normalize=False,
          diagnostics=False,
          traces=trace,
        )
      )
      traces.append(trace)
    a, b = reports
    chunk_count = len(a["chunks"])
    checks = [
      compare_windows(left, right, tolerance)
      for left, right in zip(*traces, strict=False)
    ]
    same_chunks = a["chunks"] == b["chunks"] and chunk_count > 1
    emissions = compare_emissions(a["phone_intervals"], b["phone_intervals"], args.atol)
    extras.append(
      {
        "case": "chunked",
        "mode": mode,
        "chunks": chunk_count,
        "same_chunks": same_chunks,
        "emissions": emissions,
        "windows": checks,
        "validated": same_chunks
        and a["phones"] == b["phones"]
        and emissions["equivalent"]
        and all(row["validated"] for row in checks),
      }
    )
  all_checks = [row for row in rows if "checks" in row]
  all_checks += [row for row in extras if "checks" in row]
  all_checks += [check for row in extras for check in row.get("windows", [])]
  maxima = {
    key: max(row["checks"][key].get("max_absolute_difference", 0) for row in all_checks)
    for key in ("layer12", "trained_logits", "calibrated_scores")
  }
  failures = sum(not row["validated"] for row in (*rows, *extras))
  report = {
    **lineage,
    "schema": VALIDATION_SCHEMA,
    "validated": historical_ok and failures == 0,
    "historical_prediction_agreement": sum(row["historical_match"] for row in rows),
    "fixed_prediction_agreement": sum(row["fixed"] == row["full"] for row in rows),
    "prediction_comparisons": len(rows),
    "historical_cases": len(cases),
    "chunked_cases": chunk_count,
    "failure_count": failures + sum(not row["historical_match"] for row in rows),
    "chunk_audio_sha256": file_sha256(chunk_path),
    "tolerances": tolerance,
    "max_absolute_differences": maxima,
    "metrics": scores,
    "execution": fixed.execution,
    "cohorts": sorted({case["cohort"] for case in cases}),
    "resident_model_reduction": args.resident_model_reduction,
  }
  atomic_write_text(
    output / "equivalence_rows.jsonl",
    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in (*rows, *extras)),
  )
  atomic_write_json(output / "equivalence.json", report)
  return report["validated"]


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--stage", choices=("historical", "fixed"), required=True)
  for name in ("run", "bundle", "output"):
    parser.add_argument(f"--{name}", required=True)
  parser.add_argument("--settings")
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--cache-dir")
  parser.add_argument("--limit", type=int)
  parser.add_argument("--seed", type=int)
  parser.add_argument("--chunk-input")
  parser.add_argument("--chunk-seconds", type=float)
  parser.add_argument("--atol", type=float)
  parser.add_argument("--rtol", type=float)
  parser.add_argument("--resident-model-reduction", action="store_true")
  parser.add_argument("--fixed-validation")
  args = parser.parse_args()
  settings = load_toml(args.settings).get("equivalence", {}) if args.settings else {}
  for key, default in {
    "atol": TOLERANCES["float32"]["atol"],
    "rtol": TOLERANCES["float32"]["rtol"],
    "seed": 4901,
    "limit": 24,
    "chunk_seconds": 8.0,
  }.items():
    if getattr(args, key) is None:
      setattr(args, key, settings.get(key, default))
  if not np.isfinite([args.atol, args.rtol, args.chunk_seconds]).all() or (
    min(args.atol, args.rtol, args.limit) < 0 or args.chunk_seconds <= 0
  ):
    parser.error("Expected finite nonnegative tolerances and a positive chunk duration")
  if not validate(args):
    raise SystemExit(2)


if __name__ == "__main__":
  main()
