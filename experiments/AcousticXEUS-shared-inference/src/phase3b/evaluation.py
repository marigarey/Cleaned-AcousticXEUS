"""Canonical recognition and auxiliary-head evaluation."""

from __future__ import annotations

from collections import Counter, defaultdict
from time import perf_counter

import numpy as np
import torch

from src.evaluation.alignment import align_phones
from src.evaluation.articulatory_errors import articulatory_confusions
from src.evaluation.ipa import phone_aware_normalize
from src.evaluation.metrics import aggregate, token_metrics
from src.phase3.calibration import Calibration, calibrate_logits
from src.phase3.decoding import greedy_decode, prefix_beam_decode

from .data import collate_sequences, forward_batch
from .targets import boundary_metrics


def _classification_metrics(predictions, targets, classes):
  predictions = np.asarray(predictions)
  targets = np.asarray(targets)
  rows = []
  for index, label in enumerate(classes):
    tp = int(((predictions == index) & (targets == index)).sum())
    fp = int(((predictions == index) & (targets != index)).sum())
    fn = int(((predictions != index) & (targets == index)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    rows.append(
      {
        "class": label,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0,
        "support": int((targets == index).sum()),
      }
    )
  matrix = [
    [
      int(((targets == expected) & (predictions == observed)).sum())
      for observed in range(len(classes))
    ]
    for expected in range(len(classes))
  ]
  return {
    "valid_targets": len(targets),
    "accuracy": float((predictions == targets).mean()) if len(targets) else None,
    "macro_f1": float(np.mean([row["f1"] for row in rows])) if rows else None,
    "per_class": rows,
    "confusion_matrix": matrix,
    "classes": list(classes),
  }


def evaluate_model(
  model,
  dataset,
  vocabulary,
  blank_id,
  *,
  device="cpu",
  beam_width: int | None = None,
  blank_bias: float = 0.0,
  temperature: float = 1.0,
  measure_latency: bool = False,
  score_ctc_loss: bool = False,
):
  model.to(device).eval()
  rows = []
  exclusions = defaultdict(int)
  reference_phones = admitted_phones = 0
  auxiliary = defaultdict(lambda: [[], []])
  auxiliary_frames = defaultdict(int)
  boundary_probabilities, boundary_targets, boundary_times = [], [], []
  boundary_errors = []
  latencies = []
  blank_mass = valid_frames = 0
  ctc_sum = ctc_tokens = 0
  gate_sums = Counter()
  gate_frames = Counter()
  reconstruction_batches = []
  distillation_probabilities, distillation_targets = [], []
  distillation_times, distillation_reliability = [], []
  with torch.inference_mode():
    for item in dataset:
      reference_phones += len(item["record"]["reference"])
      if item["ctc_rejection"] is not None:
        exclusions[item["ctc_rejection"]] += 1
      else:
        admitted_phones += len(item["record"]["reference"])
      batch = _to_device(collate_sequences([item], inference=True), device)
      valid = batch["mask"][0]
      start = perf_counter()
      if valid.any():
        output = forward_batch(model, batch)
        logits = output["ipa_logits"][0][valid].cpu().numpy()
      else:
        output = {"articulatory_logits": {}, "boundary_logits": None}
        logits = np.empty((0, len(vocabulary)), dtype=np.float32)
      logits = calibrate_logits(
        logits,
        blank_id,
        Calibration(blank_bias=blank_bias, temperature=temperature),
      )
      if len(logits):
        probabilities = torch.from_numpy(logits).softmax(-1)
        blank_mass += float(probabilities[:, blank_id].sum())
        valid_frames += len(logits)
      if score_ctc_loss and item["ctc_rejection"] is None:
        targets = torch.tensor(item["ctc_target"], dtype=torch.long)
        ctc_sum += float(
          torch.nn.functional.ctc_loss(
            torch.from_numpy(logits).float().log_softmax(-1).unsqueeze(1),
            targets,
            [len(logits)],
            [len(targets)],
            blank=blank_id,
            reduction="sum",
          )
        )
        ctc_tokens += len(targets)
      decoder = prefix_beam_decode if beam_width else greedy_decode
      options = {"beam_width": beam_width} if beam_width else {}
      decoded = decoder(logits, vocabulary, blank_id, **options)
      if measure_latency:
        latencies.append(perf_counter() - start)
      record = batch["records"][0]
      scorer = getattr(dataset, "score_tokens", None)
      metrics = (
        scorer(record["reference"], list(decoded.tokens))
        if scorer
        else token_metrics(record["reference"], list(decoded.tokens), features=False)
      )
      gate_outputs = output.get("acoustic_gates", {}).copy()
      if "fusion_gate" in output:
        gate_outputs["fusion"] = output["fusion_gate"]
      for group, weights in gate_outputs.items():
        observed = weights[0][valid]
        gate_sums[group] += float(observed.sum())
        gate_frames[group] += observed.numel()
      rows.append(
        {
          **metrics,
          "utt_id": record["utt_id"],
          "language": record.get("language", "unknown"),
          "cohort": record.get("cohort", "full_utterance"),
          "duration_sec": record.get("duration_sec"),
          "recording_cluster": record.get("recording_cluster", record["utt_id"]),
          "empty_prediction": not decoded.tokens,
        }
      )
      for name, values in output["articulatory_logits"].items():
        auxiliary_frames[name] += int(batch["mask"].sum())
        target = batch["frame_targets"].get(f"articulatory__{name}")
        if target is None:
          continue
        selected = batch["mask"] & (target != -100)
        auxiliary[name][0].extend(values.argmax(-1)[selected].cpu().tolist())
        auxiliary[name][1].extend(target[selected].cpu().tolist())
      if output["boundary_logits"] is not None:
        target = batch["frame_targets"].get("boundary")
        if target is not None:
          selected = batch["mask"] & torch.isfinite(target)
          boundary_probabilities.extend(
            output["boundary_logits"].sigmoid()[selected].cpu().tolist()
          )
          boundary_targets.extend(target[selected].cpu().tolist())
          boundary_times.extend(batch["timestamps"][selected].cpu().tolist())
          distances = batch["frame_targets"].get("boundary_distance_sec")
          if distances is not None:
            boundary_errors.extend(distances[selected].cpu().tolist())
        pseudo = batch["frame_targets"].get("acoustic_boundary")
        reliability = batch["frame_targets"].get("acoustic_boundary_reliability")
        if pseudo is not None and reliability is not None:
          selected = batch["mask"] & torch.isfinite(pseudo) & (reliability > 0)
          distillation_probabilities.extend(
            output["boundary_logits"].sigmoid()[selected].cpu().tolist()
          )
          distillation_targets.extend(pseudo[selected].cpu().tolist())
          distillation_times.extend(batch["timestamps"][selected].cpu().tolist())
          distillation_reliability.extend(reliability[selected].cpu().tolist())
      predictions = output.get("acoustic_predictions", {})
      targets = batch["frame_targets"].get("acoustic_targets")
      available = batch["frame_targets"].get("acoustic_valid")
      reliability = batch["frame_targets"].get("acoustic_reliability")
      if (
        predictions
        and targets is not None
        and available is not None
        and reliability is not None
      ):
        schema = getattr(model, "acoustic_schema", {})
        offsets, start_index = {}, 0
        for group, features in schema.items():
          offsets[group] = slice(start_index, start_index + len(features))
          start_index += len(features)
        selected_groups = tuple(predictions)
        reconstruction_batches.append(
          (
            torch.cat([predictions[name] for name in selected_groups], -1)
            .cpu()
            .numpy(),
            torch.cat([targets[..., offsets[name]] for name in selected_groups], -1)
            .cpu()
            .numpy(),
            torch.cat([available[..., offsets[name]] for name in selected_groups], -1)
            .cpu()
            .numpy(),
            torch.cat([reliability[..., offsets[name]] for name in selected_groups], -1)
            .cpu()
            .numpy(),
            {name: schema[name] for name in selected_groups},
          )
        )
  duration_strata = {
    name: aggregate(items) for name, items in _duration_groups(rows).items()
  }
  phone_operations = defaultdict(lambda: defaultdict(int))
  substitutions = []
  for row in rows:
    for step in align_phones(row["reference_tokens"], row["hypothesis_tokens"]):
      if step.reference_phone is not None:
        phone_operations[step.reference_phone][step.operation] += 1
      if step.operation == "substitution":
        substitutions.append((step.reference_phone, step.predicted_phone))
  per_phone = {}
  for phone, counts in phone_operations.items():
    support = sum(counts.values())
    errors = counts["substitution"] + counts["deletion"]
    per_phone[phone] = {
      **dict(counts),
      "support": support,
      "reference_error_rate": errors / support if support else None,
    }
  schema = model.articulatory_schema.classes
  art = {
    name: {
      **_classification_metrics(values[0], values[1], schema[name]),
      "coverage": len(values[1]) / auxiliary_frames[name]
      if auxiliary_frames[name]
      else None,
      "masked_or_unsupported_targets": auxiliary_frames[name] - len(values[1]),
    }
    for name, values in auxiliary.items()
  }
  boundary = (
    boundary_metrics(
      np.asarray(boundary_probabilities),
      np.asarray(boundary_targets),
      np.asarray(boundary_times),
      prediction_errors=np.asarray(boundary_errors) if boundary_errors else None,
    )
    if boundary_targets
    else None
  )
  acoustic_reconstruction = None
  if reconstruction_batches:
    from src.phase3d.evaluation import reconstruction_metrics

    predicted, target, available, reliability, groups = zip(
      *reconstruction_batches, strict=True
    )
    acoustic_reconstruction = reconstruction_metrics(
      np.concatenate(predicted, axis=1).reshape(-1, predicted[0].shape[-1]),
      np.concatenate(target, axis=1).reshape(-1, target[0].shape[-1]),
      np.concatenate(available, axis=1).reshape(-1, available[0].shape[-1]),
      np.concatenate(reliability, axis=1).reshape(-1, reliability[0].shape[-1]),
      groups[0],
    )
  acoustic_boundary = (
    boundary_metrics(
      np.asarray(distillation_probabilities),
      np.asarray(distillation_targets),
      np.asarray(distillation_times),
    )
    if distillation_targets
    else None
  )
  return {
    **recognition_summary(rows, vocabulary, blank_id),
    "blank_posterior_mass": blank_mass / valid_frames if valid_frames else None,
    "acoustic_gate_means": {
      group: gate_sums[group] / count for group, count in gate_frames.items() if count
    },
    "ctc_loss_per_target_phone": ctc_sum / ctc_tokens if ctc_tokens else None,
    "empty_prediction_rate": (
      sum(row["empty_prediction"] for row in rows) / len(rows) if rows else None
    ),
    "vocabulary_coverage": {
      "reference_phones": reference_phones,
      "admitted_reference_phones": admitted_phones,
      "coverage": admitted_phones / reference_phones if reference_phones else None,
      "ctc_ineligible_examples_scored": sum(exclusions.values()),
      "ctc_ineligibility_reasons": dict(exclusions),
    },
    "cached_inference_seconds_per_example": float(np.mean(latencies))
    if latencies
    else None,
    "duration_strata": duration_strata,
    "per_phone": per_phone,
    "articulatory_error_categories": articulatory_confusions(substitutions),
    "articulatory": art,
    "boundary": boundary,
    "acoustic_boundary_distillation": acoustic_boundary,
    "acoustic_boundary_reliability_support": float(np.sum(distillation_reliability)),
    "acoustic_reconstruction": acoustic_reconstruction,
    "rows": rows,
  }


def recognition_summary(rows, vocabulary, blank_id):
  token_counts = Counter(
    phone_aware_normalize(phone)
    for index, phone in enumerate(vocabulary)
    if index != blank_id and not phone.startswith("<")
  )
  per_language = {}
  for language, items in _groups(rows, "language").items():
    references = Counter(
      phone_aware_normalize(phone) for row in items for phone in row["reference_tokens"]
    )
    hypotheses = {
      phone_aware_normalize(phone)
      for row in items
      for phone in row["hypothesis_tokens"]
    }
    unsupported = sorted(phone for phone in references if token_counts[phone] != 1)
    per_language[language] = {
      **aggregate(items),
      "inventory": {
        "reference_types": len(references),
        "vocabulary_supported_types": len(references) - len(unsupported),
        "unsupported_or_ambiguous_types": unsupported,
        "reference_types_emitted": len(references.keys() & hypotheses),
      },
    }
  return {
    "summary": aggregate(rows) if rows else None,
    "per_language": per_language,
    "per_cohort": {
      name: aggregate(items) for name, items in _groups(rows, "cohort").items()
    },
  }


def language_deltas(result, baseline, training_counts):
  languages = {}
  for name, metrics in result["per_language"].items():
    base = baseline["per_language"][name]["micro"]["per"]
    delta = metrics["micro"]["per"] - base
    languages[name] = {
      "training_examples": training_counts.get(name, 0),
      "reference_phones": metrics["reference_phones"],
      "per_delta_pp": delta,
      "regressed": delta > 0,
    }
  represented = sorted(
    {
      values["training_examples"]
      for values in languages.values()
      if values["training_examples"] > 0
    }
  )
  cut = float(np.median(represented)) if represented else 0
  groups = defaultdict(list)
  for row in languages.values():
    count = row["training_examples"]
    name = "zero" if count == 0 else "lower" if count <= cut else "higher"
    groups[name].append(row)
  return {
    "languages": languages,
    "training_count_cutoff": cut,
    "groups": {
      name: {
        "languages": len(rows),
        "regressions": sum(row["regressed"] for row in rows),
        "mean_language_per_delta_pp": float(
          np.mean([row["per_delta_pp"] for row in rows])
        ),
      }
      for name, rows in groups.items()
    },
  }


def _groups(rows, field):
  result = defaultdict(list)
  for row in rows:
    result[row[field]].append(row)
  return result


def _duration_groups(rows):
  result = defaultdict(list)
  for row in rows:
    duration = row.get("duration_sec")
    bucket = (
      "unknown"
      if duration is None
      else "<0.5s"
      if duration < 0.5
      else "0.5-2s"
      if duration < 2
      else ">=2s"
    )
    result[bucket].append(row)
  return result


def _to_device(batch, device):
  result = dict(batch)
  for key in ("mask", "timestamps", "targets", "target_lengths", "input_lengths"):
    result[key] = batch[key].to(device)
  if "ctc_eligible" in batch:
    result["ctc_eligible"] = batch["ctc_eligible"].to(device)
  result["representations"] = {
    name: value.detach().to(device) for name, value in batch["representations"].items()
  }
  result["frame_targets"] = {
    name: value.to(device) for name, value in batch["frame_targets"].items()
  }
  return result
