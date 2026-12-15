"""Numerical and prediction equivalence checks for actual encoder truncation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.audio import load_audio
from src.config import configure_caches, load_config
from src.evaluation.ipa import segment_phones
from src.evaluation.metrics import edit_counts
from src.models.phoneticxeus import recognizer_from_config

from .truncation import truncate_backbone

TOLERANCES = {
  "float32": {"atol": 1e-5, "rtol": 1e-5},
  "float16": {"atol": 2e-3, "rtol": 2e-3},
  "bfloat16": {"atol": 1e-2, "rtol": 1e-2},
}


def collapsed_tokens(logits: np.ndarray, vocabulary, blank_id: int) -> list[str]:
  ids = np.argmax(logits, axis=-1)
  keep = np.ones(ids.shape, dtype=np.bool_)
  keep[1:] = ids[1:] != ids[:-1]
  keep &= ids != blank_id
  return [vocabulary[index] for index in ids[keep]]


def numerical_comparison(
  full: np.ndarray,
  truncated: np.ndarray,
  *,
  atol: float,
  rtol: float,
) -> dict:
  if full.shape != truncated.shape:
    return {
      "equivalent": False,
      "shape_match": False,
      "full_shape": list(full.shape),
      "truncated_shape": list(truncated.shape),
    }
  left = np.asarray(full, dtype=np.float64)
  right = np.asarray(truncated, dtype=np.float64)
  difference = np.abs(left - right)
  denominator = np.linalg.norm(left.ravel()) * np.linalg.norm(right.ravel())
  cosine = (
    float(np.dot(left.ravel(), right.ravel()) / denominator) if denominator else 1.0
  )
  return {
    "equivalent": bool(np.allclose(left, right, atol=atol, rtol=rtol)),
    "shape_match": True,
    "shape": list(left.shape),
    "max_absolute_difference": float(difference.max()) if difference.size else 0.0,
    "mean_absolute_difference": float(difference.mean()) if difference.size else 0.0,
    "cosine_similarity": cosine,
    "atol": atol,
    "rtol": rtol,
  }


def prediction_comparison(
  full_logits: np.ndarray,
  truncated_logits: np.ndarray,
  vocabulary,
  blank_id: int,
  reference: list[str] | None = None,
) -> dict:
  full = collapsed_tokens(full_logits, vocabulary, blank_id)
  truncated = collapsed_tokens(truncated_logits, vocabulary, blank_id)
  result = {
    "equivalent": full == truncated,
    "full_tokens": full,
    "truncated_tokens": truncated,
    "phone_edit_distance": edit_counts(full, truncated).errors,
    "full_per": None,
    "truncated_per": None,
    "per_difference": None,
  }
  if reference:
    full_errors = edit_counts(reference, full).errors
    truncated_errors = edit_counts(reference, truncated).errors
    result.update(
      {
        "full_per": 100 * full_errors / len(reference),
        "truncated_per": 100 * truncated_errors / len(reference),
        "per_difference": 100 * (truncated_errors - full_errors) / len(reference),
      }
    )
  return result


def evaluate(recognizer, waveform, layer: int, reference=None, precision="float32"):
  if layer not in recognizer.ctc_diagnostic_spec()["intermediate_layers"]:
    raise ValueError(
      "Full-forward equivalence currently supports intermediate CTC layers"
    )
  tolerance = TOLERANCES[precision]
  full = recognizer.phase3_ctc_output(
    waveform, representations=(str(layer),), heads=(str(layer),)
  )
  truncated = truncate_backbone(recognizer, waveform, layer=layer)
  full_hidden = full.representations[str(layer)]
  full_logits = full.logits[str(layer)]
  representation = numerical_comparison(
    full_hidden, truncated.representation, **tolerance
  )
  logits = numerical_comparison(full_logits, truncated.logits, **tolerance)
  predictions = prediction_comparison(
    full_logits,
    truncated.logits,
    full.vocabulary,
    full.blank_id,
    reference,
  )
  return {
    "validated": representation["equivalent"]
    and logits["equivalent"]
    and predictions["equivalent"],
    "layer": layer,
    "precision": precision,
    "representation": representation,
    "logits": logits,
    "predictions": predictions,
    "execution": truncated.metadata,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", required=True)
  parser.add_argument("--audio", required=True)
  parser.add_argument("--layer", type=int, default=12)
  parser.add_argument("--reference-ipa")
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  config = load_config(args.config)
  configure_caches(config)
  recognizer = recognizer_from_config(config)
  audio = load_audio(args.audio, recognizer.metadata.sampling_rate)
  reference = segment_phones(args.reference_ipa) if args.reference_ipa else None
  report = evaluate(
    recognizer,
    audio.samples,
    args.layer,
    reference,
    config["precision"].get("dtype", "float32"),
  )
  destination = Path(args.output)
  destination.parent.mkdir(parents=True, exist_ok=True)
  destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
  print(json.dumps(report, indent=2, sort_keys=True))
  if not report["validated"]:
    raise SystemExit(2)


if __name__ == "__main__":
  main()
