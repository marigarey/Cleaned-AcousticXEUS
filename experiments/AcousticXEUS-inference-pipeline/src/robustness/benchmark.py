"""Paired robustness benchmark with achieved-effect measurements."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.artifacts import atomic_write_json, atomic_write_text
from src.audio import load_audio
from src.config import configure_caches, file_sha256, load_config
from src.datasets.manifest import load_manifest
from src.diagnostics.acoustic_features import AcousticConfig, extract_acoustic_features
from src.evaluation.alignment import align_phones
from src.evaluation.articulatory_errors import describe_phone
from src.evaluation.ipa import segment_phones
from src.evaluation.metrics import aggregate, utterance_metrics
from src.evaluation.statistical_tests import paired_bootstrap_difference
from src.models.phoneticxeus import recognizer_from_config
from src.robustness.perturbations import perturb


def stratified_sample(records, limit: int | None, seed: int):
  """Deterministic language/recording round-robin cohort selection."""
  eligible = [record for record in records if record.reference_ipa is not None]
  if limit is None or limit >= len(eligible):
    return sorted(eligible, key=lambda record: (record.language, record.utt_id))
  groups: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))
  for record in eligible:
    recording = record.recording_id or record.utt_id
    groups[record.language][recording].append(record)

  def rank(value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()

  queues: dict[str, list[Any]] = {}
  for language, recordings in groups.items():
    ordered = []
    recording_queues = [
      sorted(recordings[recording], key=lambda item: rank(item.utt_id))
      for recording in sorted(recordings, key=rank)
    ]
    while any(recording_queues):
      for queue in recording_queues:
        if queue:
          ordered.append(queue.pop(0))
    queues[language] = ordered
  selected = []
  languages = sorted(queues, key=rank)
  while len(selected) < limit and any(queues.values()):
    for language in languages:
      if queues[language] and len(selected) < limit:
        selected.append(queues[language].pop(0))
  return selected


def _blank_stats_from_logits(
  recognizer, logits: np.ndarray
) -> dict[str, float | int] | None:
  try:
    blank_id = recognizer._model.model.get_blank_id()
    ids = np.argmax(logits, axis=-1)
    probabilities = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    return {
      "frames": int(len(ids)),
      "blank_argmax_rate": float(np.mean(ids == blank_id)),
      "mean_blank_posterior": float(np.mean(probabilities[:, blank_id])),
    }
  except (AttributeError, IndexError, ValueError):
    return None


def _transcribe_with_blank(recognizer, samples: np.ndarray):
  if hasattr(recognizer, "diagnostic_ctc_logits"):
    heads, transcription = recognizer.diagnostic_ctc_logits(
      samples, validate_transcription=True
    )
    if transcription is None:
      raise RuntimeError("Diagnostic transcription unexpectedly returned no result")
    return (
      transcription.processed_ipa,
      _blank_stats_from_logits(recognizer, heads["final"]),
    )
  transcription = recognizer.transcribe(samples)
  blank = None
  if hasattr(recognizer, "frame_logits"):
    blank = _blank_stats_from_logits(recognizer, recognizer.frame_logits(samples))
  return transcription.processed_ipa, blank


def _effect(samples: np.ndarray, rate: int) -> dict[str, float | None]:
  features = extract_acoustic_features(samples, rate, AcousticConfig(sample_rate=rate))

  def median(name: str) -> float | None:
    values = np.asarray(features[name], dtype=float)
    return float(np.nanmedian(values)) if np.isfinite(values).any() else None

  formants = np.asarray(features["formants_hz"], dtype=float)
  f1 = formants[:, 0] if formants.ndim == 2 and formants.shape[1] else np.asarray([])

  return {
    "duration_sec": len(samples) / rate,
    "f0_hz_median": median("f0_hz"),
    "f1_hz_median": float(np.nanmedian(f1)) if np.isfinite(f1).any() else None,
    "rms": float(np.sqrt(np.mean(samples.astype(float) ** 2))),
  }


def _duration_bin(value: float | None, *, phone: bool = False) -> str:
  if value is None:
    return "unknown"
  bounds = (0.05, 0.1, 0.2) if phone else (1.0, 3.0, 8.0)
  labels = ("very_short", "short", "medium", "long")
  for bound, label in zip(bounds, labels[:-1], strict=True):
    if value < bound:
      return label
  return labels[-1]


def _phone_strata(group: list[dict[str, Any]], prediction_field: str):
  dimensions = (
    "manner",
    "place",
    "voicing",
    "vowel_height",
    "vowel_backness",
    "vowel_rounding",
  )
  counts: dict[str, dict[str, dict[str, int]]] = defaultdict(
    lambda: defaultdict(lambda: defaultdict(int))
  )
  for row in group:
    reference = segment_phones(row["reference_ipa"])
    hypothesis = segment_phones(row[prediction_field])
    intervals = row.get("phone_intervals") or []
    for step in align_phones(reference, hypothesis):
      if step.reference_phone is None:
        counts["phone_duration"]["unassigned_insertion"]["insertions"] += 1
        continue
      properties = describe_phone(step.reference_phone)
      duration = None
      if step.reference_index is not None and step.reference_index < len(intervals):
        interval = intervals[step.reference_index]
        if "start_sec" in interval and "end_sec" in interval:
          duration = float(interval["end_sec"]) - float(interval["start_sec"])
      labels = {name: properties.get(name) for name in dimensions}
      labels["phone_duration"] = _duration_bin(duration, phone=True)
      for dimension, value in labels.items():
        label = str(value) if value is not None else "unknown"
        target = counts[dimension][label]
        target["reference_phones"] += 1
        if step.operation != "match":
          target[f"{step.operation}s"] += 1
          target["errors"] += 1
  return {
    dimension: {
      label: {
        **values,
        "error_rate": (
          values["errors"] / values["reference_phones"] * 100
          if values["reference_phones"]
          else None
        ),
      }
      for label, values in labels.items()
    }
    for dimension, labels in counts.items()
  }


def _utterance_duration_strata(group: list[dict[str, Any]]) -> dict[str, Any]:
  bins = sorted({_duration_bin(row["utterance_duration_sec"]) for row in group})
  return {
    label: {
      "baseline": aggregate(
        [
          row["baseline"]
          for row in group
          if _duration_bin(row["utterance_duration_sec"]) == label
        ]
      ),
      "perturbed": aggregate(
        [
          row["perturbed"]
          for row in group
          if _duration_bin(row["utterance_duration_sec"]) == label
        ]
      ),
    }
    for label in bins
  }


def run_benchmark(
  manifest: str | Path,
  config: dict[str, Any],
  conditions: list[tuple[str, float]],
  *,
  limit: int | None = None,
  seed: int = 0,
  background_audio: str | Path | None = None,
) -> dict[str, Any]:
  records = load_manifest(manifest)
  records = stratified_sample(records, limit, seed)
  recognizer = recognizer_from_config(config)
  background = (
    load_audio(background_audio, 16_000).samples
    if background_audio is not None
    else None
  )
  if any(name == "background_music" for name, _ in conditions) and background is None:
    raise ValueError("background_music requires --background-audio")
  rows = []
  for record_index, record in enumerate(records):
    if record.reference_ipa is None:
      continue
    audio_path = Path(record.audio_path).expanduser()
    if not audio_path.is_absolute():
      audio_path = Path(manifest).parent / audio_path
    audio = load_audio(audio_path, 16_000)
    base, base_blank = _transcribe_with_blank(recognizer, audio.samples)
    base_metrics = utterance_metrics(record.reference_ipa, base, "phone_aware")
    source_effect = _effect(audio.samples, audio.sample_rate)
    for name, strength in conditions:
      transformed = perturb(
        audio.samples,
        audio.sample_rate,
        name,
        strength,
        seed=seed + record_index,
        background=background,
      )
      prediction, perturbed_blank = _transcribe_with_blank(
        recognizer, transformed.samples
      )
      metrics = utterance_metrics(record.reference_ipa, prediction, "phone_aware")
      achieved_effect = _effect(transformed.samples, audio.sample_rate)
      rows.append(
        {
          "utt_id": record.utt_id,
          "language": record.language,
          "condition": name,
          "strength": strength,
          "seed": transformed.seed,
          "recording_id": record.recording_id or record.utt_id,
          "speaker_id": record.speaker_id,
          "utterance_duration_sec": audio.duration_sec,
          "phone_intervals": record.phone_intervals,
          "reference_policy": transformed.reference_policy,
          "may_cross_phonetic_boundary": transformed.may_cross_phonetic_boundary,
          "method": transformed.method,
          "transformation_parameters": transformed.parameters,
          "reference_ipa": record.reference_ipa,
          "baseline_prediction": base,
          "prediction": prediction,
          "prediction_consistent": prediction == base,
          "baseline": base_metrics,
          "perturbed": metrics,
          "delta_per": metrics["per"] - base_metrics["per"],
          "delta_pfer": metrics["pfer"] - base_metrics["pfer"]
          if metrics["pfer"] is not None and base_metrics["pfer"] is not None
          else None,
          "source_acoustics": source_effect,
          "achieved_acoustics": achieved_effect,
          "acoustic_changes": {
            key: (
              achieved_effect[key] - source_effect[key]
              if achieved_effect[key] is not None and source_effect[key] is not None
              else None
            )
            for key in source_effect
          },
          "baseline_blank": base_blank,
          "perturbed_blank": perturbed_blank,
        }
      )
  groups: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
  for row in rows:
    groups[(row["condition"], row["strength"])].append(row)
  summaries = []
  for (name, strength), group in sorted(groups.items()):
    perturbed = [row["perturbed"] for row in group]
    baseline = [row["baseline"] for row in group]
    baseline_rows = [
      {"utt_id": row["utt_id"], "recording_id": row["recording_id"], **row["baseline"]}
      for row in group
    ]
    perturbed_rows = [
      {"utt_id": row["utt_id"], "recording_id": row["recording_id"], **row["perturbed"]}
      for row in group
    ]

    def micro(key: str):
      return lambda values: float(aggregate(values)["micro"][key])

    intervals = {}
    for key in ("per", "pfer"):
      comparable = key == "per" or all(
        row[key] is not None for row in baseline_rows + perturbed_rows
      )
      if comparable:
        intervals[key] = paired_bootstrap_difference(
          perturbed_rows,
          baseline_rows,
          micro(key),
          cluster_field="recording_id",
          repetitions=2000,
          seed=seed,
        )
    summaries.append(
      {
        "condition": name,
        "strength": strength,
        "utterances": len(group),
        "baseline": aggregate(baseline),
        "perturbed": aggregate(perturbed),
        "mean_delta_per": float(np.mean([row["delta_per"] for row in group])),
        "mean_delta_pfer": float(
          np.mean([row["delta_pfer"] for row in group if row["delta_pfer"] is not None])
        )
        if any(row["delta_pfer"] is not None for row in group)
        else None,
        "prediction_consistency": sum(row["prediction_consistent"] for row in group)
        / len(group),
        "empty_prediction_rate": sum(
          not row["perturbed"]["hypothesis_tokens"] for row in group
        )
        / len(group),
        "reference_policy": sorted({row["reference_policy"] for row in group}),
        "paired_recording_cluster_intervals": intervals,
        "by_language": {
          language: {
            "baseline": aggregate(
              [row["baseline"] for row in group if row["language"] == language]
            ),
            "perturbed": aggregate(
              [row["perturbed"] for row in group if row["language"] == language]
            ),
          }
          for language in sorted({row["language"] for row in group})
        },
        "by_utterance_duration": _utterance_duration_strata(group),
        "phone_strata": {
          "baseline": _phone_strata(group, "baseline_prediction"),
          "perturbed": _phone_strata(group, "prediction"),
        },
      }
    )
  return {
    "schema": "phase2-robustness-v2",
    "seed": seed,
    "selection": "deterministic_language_recording_stratified_round_robin",
    "cohort_utterances": len(records),
    "background_audio_sha256": (
      file_sha256(background_audio) if background_audio is not None else None
    ),
    "conditions": summaries,
    "rows": rows,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--manifest", required=True)
  parser.add_argument("--config", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument(
    "--condition", action="append", required=True, help="NAME=STRENGTH"
  )
  parser.add_argument("--limit", type=int)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--background-audio")
  args = parser.parse_args()
  config = load_config(args.config)
  configure_caches(config)
  conditions = [
    (value.partition("=")[0], float(value.partition("=")[2]))
    for value in args.condition
  ]
  report = run_benchmark(
    args.manifest,
    config,
    conditions,
    limit=args.limit,
    seed=args.seed,
    background_audio=args.background_audio,
  )
  rows = report.pop("rows")
  output = Path(args.output)
  output.mkdir(parents=True, exist_ok=True)
  atomic_write_json(output / "robustness.json", report)
  atomic_write_text(
    output / "robustness_rows.jsonl",
    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
  )


if __name__ == "__main__":
  main()
