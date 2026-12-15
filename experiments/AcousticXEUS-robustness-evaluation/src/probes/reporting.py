"""Publish probe metrics and join held-out phone outcomes to diagnostics."""

from __future__ import annotations

import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from src.artifacts import sha256_json
from src.config import file_sha256
from src.datasets.partial_reference import read_rows
from src.evaluation.ipa import phone_aware_normalize
from src.models.phoneticxeus import CHECKPOINT_SHA256
from src.probes.alignment import rep_key
from src.probes.storage import StorageGuard, publish_bytes, publish_json
from src.probes.targets import ACOUSTIC_COLUMNS

OUTCOMES = ("deletion", "substitution", "match")


def _alignment_outcomes(
  record: dict, references: list[str], digest: str
) -> dict[int, str]:
  if "audio_sha256" in record and record["audio_sha256"] not in {None, digest}:
    raise ValueError("Phone error audio fingerprint disagrees with corpus")
  if [phone_aware_normalize(p) for p in record["reference_tokens"]] != references:
    raise ValueError("Phone error reference sequence differs from the probe corpus")
  result = {}
  for step in record["alignment"]:
    idx = step["reference_index"]
    if idx is None:
      continue
    if (
      idx in result
      or not 0 <= idx < len(references)
      or step["operation"] not in OUTCOMES
      or phone_aware_normalize(step["reference_phone"]) != references[idx]
    ):
      raise ValueError("Invalid joined phone-level edit alignment")
    result[idx] = step["operation"]
  if len(result) != len(references):
    raise ValueError("Phone error alignment does not cover the whole reference")
  return result


def _context(root: Path, row: dict, references: list[str]) -> tuple[dict, list[dict]]:
  path = root / "spans" / f"{sha256_json(row['utt_id'])}.json"
  if not path.is_file():
    return {}, []
  context = json.loads(path.read_text())
  if (
    context["utt_id"],
    context["audio_sha256"],
    context["source_recording_sha256"],
  ) != (row["utt_id"], row["audio_sha256"], row["source_recording_sha256"]):
    raise ValueError("CTC context shard identity differs from the probe corpus")
  layers = context["conditions"]["original"]["layers"]
  supports = {name: layer["reference_phone_support"] for name, layer in layers.items()}
  if any([p["phone"] for p in support] != references for support in supports.values()):
    raise ValueError("CTC context phone sequence differs from the probe annotations")
  if any(
    abs(p["start_in_target_sec"] - interval["start_sec"]) > 1e-8
    or abs(p["end_in_target_sec"] - interval["end_sec"]) > 1e-8
    for p, interval in zip(
      supports["final"],
      (i for i in row["intervals"] if i["kind"] == "known"),
      strict=True,
    )
  ):
    raise ValueError("CTC context phone intervals differ from the probe annotations")
  edits = layers["final"]["scores"]["target_frames"]["phone_operations"]
  outcomes, diagnostics = {}, []
  for idx, operation in enumerate(edits):
    choices = [key for key in OUTCOMES if operation[key]]
    if len(choices) != 1:
      raise ValueError("CTC context row has ambiguous edit outcome")
    outcomes[idx] = choices[0]
    final = supports["final"][idx]
    intermediate = [supports[layer][idx] for layer in ("4", "8", "12")]
    available = [
      entry["argmax_frames"] > 0
      for entry in intermediate
      if entry["frames"] and entry["vocabulary_supported"]
    ]
    posteriors = [
      entry["mean_posterior"]
      for entry in [*intermediate, final]
      if entry["mean_posterior"] is not None
    ]
    diagnostics.append(
      {
        "ctc_reference_peak_posterior": final["peak_posterior"],
        "ctc_final_target_mean_max_nonblank": layers["final"][
          "mean_max_nonblank_probability"
        ],
        "ctc_reference_posterior_spread": max(posteriors) - min(posteriors)
        if len(posteriors) > 1
        else None,
        "intermediate_argmax_support_disagreement": float(
          0 < sum(available) < len(available)
        )
        if len(available) >= 2
        else None,
      }
    )
  return outcomes, diagnostics


def _probe_outcomes(fit: dict, fit_root: Path) -> dict:
  result = defaultdict(dict)
  for target in ("phone_identity", "f0_hz", "f1_reliable_vowel_hz"):
    probe = fit["probes"]["phone"].get(target, {})
    if probe.get("status") != "complete":
      continue
    with np.load(
      fit_root / "phone" / target / "predictions.npz", allow_pickle=False
    ) as data:
      ids = list(zip(data["row_ids"].tolist(), data["local_ids"].tolist(), strict=True))
      truth = data["truth"]
      for layer in fit["layers"]:
        prediction = data[f"prediction_{rep_key(layer)}"]
        values = (
          (prediction == truth)
          if target == "phone_identity"
          else np.abs(prediction - truth)
        )
        label = "correct" if target == "phone_identity" else "absolute_error"
        for key, value in zip(ids, values, strict=True):
          result[key][f"probe_{target}_{label}/{layer}"] = float(value)
  return result


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
  if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
    return None
  return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def correlate(rows: list[dict], *, minimum: int) -> dict:
  fields = (
    "language",
    "speaker",
    "phone",
    "boundary_position",
    "utterance_duration_bin",
  )
  groups = {field: defaultdict(list) for field in fields}
  for index, row in enumerate(rows):
    for field in fields:
      groups[field][row[field]].append(index)
  keys = sorted({feature for row in rows for feature in row["measurements"]})
  results = {}
  for feature in keys:
    x = np.asarray([row["measurements"].get(feature) for row in rows], dtype=float)
    results[feature] = {}
    for outcome in OUTCOMES:
      y = np.asarray([row["outcome"] == outcome for row in rows], dtype=float)
      valid = np.isfinite(x)
      by_field = {}
      for field, values in groups.items():
        strata = {}
        for value, indexes in values.items():
          ids = np.asarray(indexes)
          ids = ids[valid[ids]]
          if len(ids) >= minimum:
            strata[value] = {
              "phones": len(ids),
              "positives": int(y[ids].sum()),
              "rho": _spearman(x[ids], y[ids]),
            }
        by_field[field] = strata
      results[feature][outcome] = {
        "valid_phones": int(valid.sum()),
        "rho": _spearman(x[valid], y[valid]),
        "strata": by_field,
      }
  return results


def join_errors(
  rows: list[dict],
  aligned: dict,
  fit: dict,
  fit_root: Path,
  output: Path,
  *,
  errors: Path | None,
  contexts: Path | None,
  minimum: int,
  guard: StorageGuard | None = None,
) -> dict:
  hashes = {}
  if errors:
    hashes["phone_alignments_sha256"] = file_sha256(errors)
  if contexts:
    hashes["context_identity_sha256"] = file_sha256(contexts / "identity.json")
    identity = json.loads((contexts / "identity.json").read_text())
    if identity.get("checkpoint_sha256") != CHECKPOINT_SHA256:
      raise ValueError("CTC context diagnostics use a different checkpoint")
    recovered_hashes = {
      row["input_sha256"]["manifest"]
      for row in rows
      if row["source_kind"] == "recovered"
    }
    if recovered_hashes and identity["input_sha256"]["spans"] not in recovered_hashes:
      raise ValueError("CTC context diagnostics use a different recovered manifest")
  supplied = read_rows(errors) if errors else {}
  probe = _probe_outcomes(fit, fit_root)
  joined = []
  coverage = Counter()
  for row_index, (row, shard) in enumerate(zip(rows, aligned["index"], strict=True)):
    if row["partition"] != "test":
      continue
    key = row["utt_id"]
    refs = [i["phone"] for i in row["intervals"] if i["kind"] == "known"]
    ext = supplied.get(key)
    try:
      edits = _alignment_outcomes(ext, refs, row["audio_sha256"]) if ext else {}
      if ext and not ext.get("audio_sha256"):
        coverage["alignment_rows_without_audio_sha256"] += 1
      context_edits, confidence = (
        _context(contexts, row, refs) if contexts else ({}, [])
      )
      if edits and context_edits and edits != context_edits:
        raise ValueError(
          "Joined phone error protocols give different reference outcomes"
        )
    except ValueError as exc:
      raise ValueError(f"{key}: {exc}") from exc
    edits = edits or context_edits
    if not edits:
      coverage["test_clips_without_errors"] += 1
      continue
    coverage["test_clips_with_errors"] += 1
    coverage["test_clips_with_ctc_support"] += bool(confidence)
    if file_sha256(shard["path"]) != shard["sha256"]:
      raise ValueError(f"Altered aligned input for phone-error analysis: {key}")
    with np.load(shard["path"], allow_pickle=False) as archive:
      ids = archive["phone_ids"]
      values = archive["phone_acoustic"]
      duration = archive["phone_target_phone_duration_sec"]
      reliability = archive["phone_formant_reliability"]
      voicing = archive["phone_voicing_probability"]
      coverage["reference_phones_without_common_pool"] += len(edits) - len(ids)
      for index, phone in enumerate(ids.tolist()):
        features = {
          name: value
          for name, value in zip(ACOUSTIC_COLUMNS, values[index].tolist(), strict=True)
        }
        finite = reliability[index][np.isfinite(reliability[index])]
        measurements = {
          **features,
          "phone_duration_sec": float(duration[index]),
          "formant_reliability": float(finite.mean()) if len(finite) else None,
          "acoustic_voicing_probability": float(voicing[index]),
          **(confidence[phone] if confidence else {}),
          **probe[row_index, phone],
        }
        seconds = row["parent_duration_sec"]
        joined.append(
          {
            "utt_id": key,
            "audio_sha256": row["audio_sha256"],
            "phone_index": phone,
            "recording": row["source_recording_sha256"],
            "phone": refs[phone],
            "language": row["language"],
            "speaker": row["speaker_id"] if row["speaker_reliable"] else "unknown",
            "boundary_position": "first"
            if phone == 0
            else "last"
            if phone == len(refs) - 1
            else "interior",
            "utterance_duration_sec": seconds,
            "probe_clip_duration_sec": row["duration_sec"],
            "utterance_duration_bin": "<0.5s"
            if seconds < 0.5
            else "0.5–2s"
            if seconds < 2
            else ">=2s",
            "outcome": edits[phone],
            "measurements": {
              name: value if value is not None and np.isfinite(value) else None
              for name, value in measurements.items()
            },
          }
        )
  publish_bytes(
    output / "phone_error_join.jsonl",
    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in joined).encode(),
    guard,
  )
  return {
    **hashes,
    "joined_phones": len(joined),
    "coverage": dict(coverage),
    "outcomes": dict(Counter(row["outcome"] for row in joined)),
    "min_stratum_phones": minimum,
    "associations": correlate(joined, minimum=minimum),
    "interpretation": (
      "Descriptive stratified correlations. Timing, annotation and "
      "recording confounds can remain."
    ),
  }


def publish(
  fit: dict,
  coverage: dict,
  alignment: dict,
  errors: dict,
  output: Path,
  *,
  guard: StorageGuard | None = None,
) -> None:
  report = {
    "corpus": coverage,
    "alignment": {k: v for k, v in alignment.items() if k != "index"},
    "fit": fit,
    "phone_errors": errors,
    "interpretation": (
      "Held-out linear decodability describes information accessibility. "
      "A probe does not establish use by the recognition head."
    ),
  }
  publish_json(output / "report.json", report, guard)
  stream = io.StringIO()
  writer = csv.writer(stream)
  writer.writerow(
    [
      "level",
      "target",
      "task",
      "representation",
      "train",
      "validation",
      "test",
      "metric",
      "value",
    ]
  )
  for level, probes in fit["probes"].items():
    for target, probe in probes.items():
      for name, result in probe.get("results", {}).items():
        for metric, value in result["test"].items():
          if isinstance(value, (int, float)) or value is None:
            writer.writerow(
              [
                level,
                target,
                probe["task"],
                name,
                *(probe["support"][split] for split in ("train", "validation", "test")),
                metric,
                value,
              ]
            )
  publish_bytes(output / "metrics.csv", stream.getvalue().encode(), guard)
  stream = io.StringIO()
  writer = csv.writer(stream)
  writer.writerow(
    [
      "level",
      "target",
      "metric",
      "comparison",
      "difference",
      "ci95_low",
      "ci95_high",
      "recordings",
    ]
  )
  for level, probes in fit["probes"].items():
    for target, probe in probes.items():
      paired = probe.get("paired_layer_effects")
      if paired:
        for pair, effect in paired["effects"].items():
          writer.writerow(
            [
              level,
              target,
              paired["metric"],
              pair,
              effect["difference"],
              *(effect["ci95"] or (None, None)),
              paired["recordings"],
            ]
          )
  publish_bytes(output / "paired_layer_effects.csv", stream.getvalue().encode(), guard)
  _figures(fit, output, guard)


def _figures(fit: dict, output: Path, guard: StorageGuard | None) -> None:
  from matplotlib.backends.backend_agg import FigureCanvasAgg
  from matplotlib.figure import Figure

  for level, probes in fit["probes"].items():
    for task, metric, label in (
      ("regression", "r2", "Held-out R²"),
      ("classification", "macro_f1", "Held-out macro F1"),
    ):
      selected = [
        target
        for target, info in probes.items()
        if info["task"] == task and info["status"] == "complete"
      ]
      if not selected:
        continue
      layers = fit["layers"]
      matrix = np.asarray(
        [
          [probes[target]["results"][layer]["test"][metric] for target in selected]
          for layer in layers
        ],
        dtype=float,
      )
      figure = Figure(
        figsize=(max(6, 0.63 * len(selected) + 2), 3.7), layout="constrained"
      )
      FigureCanvasAgg(figure)
      ax = figure.subplots()
      colors = ax.imshow(
        matrix,
        aspect="auto",
        cmap="RdBu" if task == "regression" else "viridis",
        vmin=-1 if task == "regression" else 0,
        vmax=1,
      )
      ax.set_xticks(
        range(len(selected)),
        [t.replace("_", " ") for t in selected],
        rotation=43,
        ha="right",
      )
      ax.set_yticks(range(len(layers)), layers)
      for i, j in np.ndindex(matrix.shape):
        value = matrix[i, j]
        light = np.isfinite(value) and (
          abs(value) > 0.65 if task == "regression" else value < 0.55
        )
        ax.text(
          j,
          i,
          f"{value:.2f}" if np.isfinite(value) else "—",
          ha="center",
          va="center",
          fontsize=8,
          color="white" if light else "black",
        )
      ax.set_title(f"{level.title()} probes · {label}")
      figure.colorbar(
        colors, ax=ax, label=label, extend="min" if task == "regression" else "neither"
      )
      for suffix in ("svg", "png"):
        with io.BytesIO() as data:
          figure.savefig(data, dpi=300, format=suffix)
          publish_bytes(output / f"{level}-{task}.{suffix}", data.getvalue(), guard)
