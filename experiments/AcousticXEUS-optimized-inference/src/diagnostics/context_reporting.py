"""Summarize paired context conditions with recording-clustered intervals."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

METHODS = ("target_frames", "full_contained", "full_midpoint")
ERRORS = ("substitution", "deletion", "insertion")
POSTERIORS = (
  "mean_blank_probability",
  "blank_argmax_fraction",
  "mean_max_nonblank_probability",
  "max_nonblank_probability",
  "mean_frame_entropy_nats",
  "target_frames",
)


def _error_rates(scores: list[dict]) -> dict:
  refs = sum(s["reference_phones"] for s in scores)
  edits = {k: sum(s[k] for s in scores) for k in ERRORS}
  return {
    "examples": len(scores),
    "reference_phones": refs,
    "edits": edits,
    "emitted_phones": sum(s["emitted_phones"] for s in scores)
    if "emitted_phones" in scores[0]
    else None,
    "per_percent": 100 * sum(edits.values()) / refs if refs else None,
    **{f"{k}_percent": 100 * v / refs if refs else None for k, v in edits.items()},
    **{
      f"{k}_rate": sum(s[k] for s in scores) / len(scores)
      for k in ("empty", "raw_empty", "postprocessing_empty")
    },
  }


def _means(rows: list[dict], names: tuple[str, ...]) -> dict:
  return {
    key: float(np.mean(values))
    if (values := [r[key] for r in rows if r[key] is not None])
    else None
    for key in names
  }


def _summary_layer(analyses: list[dict]) -> dict:
  phone_support = [
    p for analysis in analyses for p in analysis["reference_phone_support"]
  ]
  return {
    **_means(analyses, POSTERIORS),
    "total_target_frames": sum(a["target_frames"] for a in analyses),
    "available_reference_phone_intervals": sum(p["frames"] > 0 for p in phone_support),
    "vocabulary_supported_reference_phones": sum(
      p["vocabulary_supported"] for p in phone_support
    ),
    "reference_phone_support": _means(
      phone_support, ("mean_posterior", "peak_posterior")
    ),
    "scores": {m: _error_rates([a["scores"][m] for a in analyses]) for m in METHODS},
  }


def _blank_associations(pairs: list[tuple[dict, dict]]) -> dict:
  result = {}
  for group, metric in (
    ("waveform", "silence_proportion"),
    ("normalized_target", "rms"),
  ):
    values = []
    for left, right in pairs:
      a, b = (
        data["layers"]["final"]["mean_blank_probability"] for data in (left, right)
      )
      if a is not None and b is not None:
        values.append((left[group][metric] - right[group][metric], a - b))
    sample = np.asarray(values)
    rho = None
    if len(sample) >= 3 and np.all(np.ptp(sample, axis=0) > 0):
      rho = float(spearmanr(sample[:, 0], sample[:, 1]).statistic)
    result[f"{group}/{metric}"] = {"paired_spans": len(values), "spearman_rho": rho}
  return result


def _group_phone_scores(analyses: list[dict], method: str) -> dict:
  by_key: dict[str, list[dict]] = defaultdict(list)
  for analysis in analyses:
    score = analysis["scores"][method]
    for data, operation in zip(
      analysis["reference_phone_support"], score["phone_operations"], strict=True
    ):
      duration = data["end_in_target_sec"] - data["start_in_target_sec"]
      duration_bin = (
        "<40ms" if duration < 0.04 else "40-79ms" if duration < 0.08 else ">=80ms"
      )
      for group in (f"duration/{duration_bin}", f"position/{data['position']}"):
        by_key[group].append(
          {
            **operation,
            "reference_phones": 1,
            "empty": score["empty"],
            "raw_empty": score["raw_empty"],
            "postprocessing_empty": score["postprocessing_empty"],
          }
        )
  return {
    group: {**_error_rates(scores), "empty_rate_unit": "reference_phone"}
    for group, scores in sorted(by_key.items())
  }


def _condition_summary(entries: list[tuple[dict, dict]]) -> dict:
  finals = [entry[1]["layers"]["final"] for entry in entries]
  stratified = {}
  for method in METHODS:
    groups: dict[str, list[dict]] = defaultdict(list)
    for (row, _), final in zip(entries, finals, strict=True):
      score = final["scores"][method]
      length = "<0.5s" if row["duration_sec"] < 0.5 else ">=0.5s"
      for key in (
        f"language/{row['language']}",
        f"original_status/{row['original_status']}",
        f"span_duration/{length}",
      ):
        groups[key].append(score)
    stratified[method] = {
      **{group: _error_rates(scores) for group, scores in sorted(groups.items())},
      **_group_phone_scores(finals, method),
    }
  geometry = [entry[1]["geometry"] for entry in entries]
  return {
    "examples": len(entries),
    "mean_left_context_sec": float(np.mean([x["left_context_sec"] for x in geometry])),
    "mean_right_context_sec": float(
      np.mean([x["right_context_sec"] for x in geometry])
    ),
    "truncated_context_examples": sum(x["boundary_truncated"] for x in geometry),
    "two_sided_context_examples": sum(x["has_two_sided_context"] for x in geometry),
    "zero_added_context_examples": sum(
      x["left_context_sec"] == x["right_context_sec"] == 0 for x in geometry
    ),
    "waveform": _means(
      [entry[1]["waveform"] for entry in entries],
      ("rms", "peak", "mean", "variance", "silence_proportion"),
    ),
    "normalized_target": _means(
      [entry[1]["normalized_target"] for entry in entries],
      ("rms", "peak", "mean", "variance"),
    ),
    "target_waveform_difference": _means(
      [entry[1]["target_waveform_difference"] for entry in entries], ("rms", "max_abs")
    ),
    "crossing_emissions": sum(a["crossing_emissions"] for a in finals),
    "outside_emissions": sum(a["outside_emissions"] for a in finals),
    "full_emitted_phones": sum(a["full_emitted_phones"] for a in finals),
    "full_raw_empty_examples": sum(a["full_raw_empty"] for a in finals),
    "full_postprocessing_empty_examples": sum(
      a["full_postprocessing_empty"] for a in finals
    ),
    "layers": {
      layer: _summary_layer([entry[1]["layers"][layer] for entry in entries])
      for layer in entries[0][1]["layers"]
    },
    "strata": stratified,
  }


def _vectors(analysis: dict, method: str) -> np.ndarray:
  score = analysis["scores"][method]
  errors = [score[key] for key in ERRORS]
  return np.array(
    [
      [100 * sum(errors), score["reference_phones"]],
      *[[100 * value, score["reference_phones"]] for value in errors],
      [100 * score["empty"], 1],
      [100 * score["raw_empty"], 1],
      [100 * score["postprocessing_empty"], 1],
      *[[0, 0] if analysis[k] is None else [analysis[k], 1] for k in POSTERIORS],
    ],
    dtype=float,
  )


def paired_intervals(
  pairs: list[tuple[str, dict, dict]], method: str, *, repetitions: int, seed: int
) -> dict:
  clusters: dict[str, np.ndarray] = {}
  for recording, left, right in pairs:
    pair = np.stack([_vectors(left, method), _vectors(right, method)])
    pair[:, np.any(pair[:, :, 1] == 0, axis=0), :] = 0
    if recording in clusters:
      clusters[recording] += pair
    else:
      clusters[recording] = pair
  grouped = np.stack([clusters[key] for key in sorted(clusters)])
  n = len(grouped)

  def difference(data: np.ndarray) -> np.ndarray:
    denominator = data[..., 1]
    rates = np.divide(
      data[..., 0],
      denominator,
      out=np.full_like(denominator, np.nan),
      where=denominator > 0,
    )
    return rates[..., 0, :] - rates[..., 1, :]

  observed = difference(grouped.sum(axis=0))
  metrics = [
    "per_percent",
    *(f"{key}_percent" for key in ERRORS),
    "empty_percent",
    "raw_empty_percent",
    "postprocessing_empty_percent",
    *POSTERIORS,
  ]
  rng = np.random.default_rng(seed)
  draws = rng.multinomial(n, np.full(n, 1 / n), size=repetitions)
  sampled = draws @ grouped.reshape(n, -1)
  differences = difference(sampled.reshape(repetitions, *grouped.shape[1:]))
  estimates = {}
  for index, name in enumerate(metrics):
    finite = differences[:, index][np.isfinite(differences[:, index])]
    ci = (
      [float(x) for x in np.quantile(finite, (0.025, 0.975))]
      if n >= 2 and len(finite)
      else None
    )
    estimates[name] = {
      "difference": float(observed[index]) if np.isfinite(observed[index]) else None,
      "ci95": ci,
      "valid_bootstrap_draws": len(finite),
    }
  return {"spans": len(pairs), "recording_clusters": n, "metrics": estimates}


def summarize(rows: list[dict], settings: dict[str, Any]) -> dict:
  entries: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
  for row in rows:
    for name, data in row["conditions"].items():
      entries[name].append((row, data))
  comparisons = [
    (name, "original") for name in entries if name != "original" and "+" not in name
  ]
  comparisons += [
    (name, name.replace("real_", "silence_", 1))
    for name in entries
    if name.startswith("real_") and "+" not in name
  ]
  comparisons += [(name, name.split("+", 1)[0]) for name in entries if "+" in name]
  comparisons += [
    (name, name.replace("real_", "silence_", 1))
    for name in entries
    if name.startswith("real_") and "+" in name
  ]
  effects = {}
  blank_associations = {}
  for left, right in comparisons:
    layers = {}
    for layer in entries[left][0][1]["layers"]:
      pairs = [
        (
          row["source_recording_sha256"],
          data["layers"][layer],
          row["conditions"][right]["layers"][layer],
        )
        for row, data in entries[left]
        if right in row["conditions"]
      ]
      if pairs:
        layers[layer] = {
          method: paired_intervals(
            pairs,
            method,
            repetitions=settings["bootstrap_repetitions"],
            seed=settings["seed"],
          )
          for method in METHODS
        }
    effects[f"{left} minus {right}"] = layers
    blank_associations[f"{left} minus {right}"] = _blank_associations(
      [
        (data, row["conditions"][right])
        for row, data in entries[left]
        if right in row["conditions"]
      ]
    )
  return {
    "spans": len(rows),
    "recording_clusters": len({r["source_recording_sha256"] for r in rows}),
    "shorter_than_half_second_spans": sum(r["duration_sec"] < 0.5 for r in rows),
    "conditions": {name: _condition_summary(group) for name, group in entries.items()},
    "paired_effects": effects,
    "descriptive_associations_with_final_blank_change": blank_associations,
  }


def figures(cohort: str, summary: dict, output: Path, milliseconds: list[int]) -> None:
  from matplotlib.backends.backend_agg import FigureCanvasAgg
  from matplotlib.figure import Figure

  figure = Figure(figsize=(10.5, 3.5), layout="constrained")
  FigureCanvasAgg(figure)
  axes = figure.subplots(1, 3)
  for kind, color in (("real", "#176b74"), ("silence", "#a54d36")):
    originals = summary["conditions"]["original"]["layers"]["final"]
    rows = [originals] + [
      summary["conditions"][f"{kind}_{ms}ms"]["layers"]["final"] for ms in milliseconds
    ]
    metrics = (
      [r["scores"]["full_contained"]["per_percent"] for r in rows],
      [r["mean_blank_probability"] for r in rows],
      [r["scores"]["full_contained"]["deletion_percent"] for r in rows],
    )
    for axis, values in zip(axes, metrics, strict=True):
      axis.plot([0, *milliseconds], values, "o-", color=color, label=kind)
  for axis, title in zip(
    axes,
    ("Target PER (%)", "Mean CTC blank probability", "Target deletions (%)"),
    strict=True,
  ):
    axis.set(xlabel="Requested context per side (ms)", ylabel=title)
    axis.grid(axis="y", alpha=0.25)
  axes[0].legend(frameon=False)
  figure.suptitle(f"{cohort.replace('_', ' ').title()} · {summary['spans']:,} spans")
  for extension in ("svg", "png"):
    figure.savefig(output / f"context-{cohort}.{extension}", dpi=300)

  depth = Figure(figsize=(7.5, 3.5), layout="constrained")
  FigureCanvasAgg(depth)
  blank_axis, delete_axis = depth.subplots(1, 2)
  size = 250 if 250 in milliseconds else milliseconds[-1]
  heads = ("4", "8", "12", "final")
  for condition, label, color in (
    ("original", "Original", "#5b6175"),
    (f"real_{size}ms", "Real context", "#176b74"),
    (f"silence_{size}ms", "Silence", "#a54d36"),
  ):
    layers = summary["conditions"][condition]["layers"]
    blank_axis.plot(
      heads,
      [layers[h]["mean_blank_probability"] for h in heads],
      "o-",
      color=color,
      label=label,
    )
    delete_axis.plot(
      heads,
      [layers[h]["scores"]["full_contained"]["deletion_percent"] for h in heads],
      "o-",
      color=color,
    )
  blank_axis.set(xlabel="CTC head", ylabel="Mean target blank probability")
  delete_axis.set(xlabel="CTC head", ylabel="Target deletions (%)")
  blank_axis.legend(frameon=False)
  depth.suptitle(
    f"CTC depth · {size} ms requested per side · {cohort.replace('_', ' ')}"
  )
  for extension in ("svg", "png"):
    depth.savefig(output / f"ctc-depth-{cohort}.{extension}", dpi=300)
