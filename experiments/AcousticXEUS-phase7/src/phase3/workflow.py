"""Run the offline, resumable Phase 3A decoder study."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.artifacts import atomic_write_json, atomic_write_text, sha256_json
from src.config import file_sha256, load_toml
from src.evaluation.ipa import phone_aware_normalize
from src.models.phoneticxeus import resolve_device
from src.profiling.stats import summarize
from src.workflow import _exclusive_lock, _progress

from .cache import CacheError, estimate_logit_storage
from .corpus import examples, load_verified_corpus, split_development
from .evaluation import (
  confidence_events,
  evaluate_decoded,
  grid_candidates,
  score,
  summarize_rows,
)
from .experiments import Experiment, decode_experiment, named_experiments
from .extraction import _cache, extract, mock_rows, profile_end_to_end, source_identity
from .reporting import confidence_figure
from .training import infer_gate, restore_gate, train_gate
from .uncertainty import summarize_uncertainty

STAGES = {
  "preflight": (),
  "prepare": ("preflight",),
  "estimate": ("prepare",),
  "extract": ("estimate", "prepare"),
  "baseline": ("prepare", "extract"),
  "calibrate": ("prepare", "extract", "baseline"),
  "static_fusion": ("prepare", "extract", "baseline"),
  "adaptive_fusion": ("prepare", "extract", "baseline"),
  "train_gate": ("prepare", "extract", "baseline"),
  "select": (
    "prepare",
    "extract",
    "baseline",
    "calibrate",
    "static_fusion",
    "adaptive_fusion",
    "train_gate",
  ),
  "development": ("prepare", "extract", "select"),
  "profile": ("development",),
  "synthesis": ("development", "profile"),
}
TEST_STAGES = {"lock_test": ("prepare", "development"), "locked_test": ()}


def _load(path):
  return json.loads(path.read_text(encoding="utf-8"))


def _recordings(records):
  return sorted({row["recording_cluster"] for row in records})


def _decode(records, cache, experiment, gate_artifact=None, *, detailed=False):
  gate = restore_gate(gate_artifact) if experiment.adaptive == "trainable" else None
  vocabulary = tuple(cache.identity["vocabulary"])
  blank = cache.identity["blank_id"]
  rows = []
  for record in records:
    key = record["utt_id"]
    try:
      logits, mask, _, meta = cache.read(key)
    except CacheError:
      rows.append(
        score(record, [], error="missing_or_corrupt_logits", features=detailed)
      )
      continue
    valid = {head: values[mask] for head, values in logits.items()}
    started = perf_counter()
    weights = (
      infer_gate(
        gate, valid, blank, record["duration_sec"], gate_artifact["smoothing_radius"]
      )
      if gate is not None
      else None
    )
    decoded, info = decode_experiment(
      valid,
      vocabulary,
      blank,
      experiment,
      duration_sec=record["duration_sec"],
      trainable_weights=weights,
    )
    decoder_cost = perf_counter() - started
    kept = [
      i
      for i, token in enumerate(decoded.tokens)
      if not (token.startswith("<") and token.endswith(">"))
    ]
    tokens = [phone_aware_normalize(decoded.tokens[i]) for i in kept]
    row = score(record, tokens, features=detailed)
    confidence = info["phone_confidence_proxy"]
    row.update(
      {
        "decoder_seconds": decoder_cost,
        "extraction_seconds": meta["extraction_seconds"],
        "audio_loading_seconds": meta["audio_loading_seconds"],
        "forward_calls": meta["forward_calls"],
        "upstream_validation": meta["upstream_validation"],
        "mean_fusion_weights": info["mean_fusion_weights"],
        "phone_confidence_proxy": [confidence[i] for i in kept]
        if confidence is not None
        else None,
      }
    )
    if detailed:
      uncertainty = summarize_uncertainty(valid, blank)
      row["uncertainty"] = {
        f"{head}.{name}": value
        for head, features in uncertainty["heads"].items()
        for name, value in features.items()
      } | uncertainty["head_disagreement"]
      row["acoustic_conditions"] = meta.get("acoustic_conditions", {})
    rows.append(row)
  if rows and all(row.get("error") for row in rows):
    raise CacheError(
      "No usable logits for this partition. Verify or resume extraction."
    )
  return rows


def _metrics(rows):
  return {
    "overall_selection_only": evaluate_decoded(rows),
    "cohorts": {
      kind: evaluate_decoded([row for row in rows if row["cohort"] == kind])
      for kind in sorted({row["cohort"] for row in rows})
    },
  }


def _profile(rows):
  successful = [row for row in rows if not row["error"]]
  if not successful:
    return {"coverage": 0}
  decoder = [row["decoder_seconds"] for row in successful]
  combined = [row["extraction_seconds"] + row["decoder_seconds"] for row in successful]
  duration = sum(row["duration_sec"] for row in successful)
  return {
    "coverage": len(successful) / len(rows),
    "decoder": summarize(decoder),
    "estimated_end_to_end": summarize(combined),
    "estimated_end_to_end_rtf": sum(combined) / duration,
    "decoder_rtf": sum(decoder) / duration,
    "timing_method": "summed offline per-utterance timings",
    "deployment_backbone_forwards": sum(row["forward_calls"] for row in successful),
    "backbone_forwards_during_cached_decode": 0,
  }


def _threshold(rows, thresholds, risk_limit):
  events = list(confidence_events(rows))
  if not events:
    return None
  best = (0, None)
  for threshold in sorted(thresholds):
    selected = [correct for proxy, correct in events if proxy >= threshold]
    if len(selected) > best[0] and 1 - np.mean(selected) <= risk_limit:
      best = (len(selected), threshold)
  return best[1]


def _expand(experiment, values):
  base = asdict(experiment)
  for key, value in values.items():
    if key in base["calibration"]:
      base["calibration"][key] = value
    elif key == "alternate_weight" and experiment.adaptive == "rule":
      base["adaptive_options"][key] = value
    elif key.startswith("rule."):
      base["adaptive_options"][key.split(".", 1)[1]] = value
    elif key == "layer12_weight":
      base["weights"] = {"12": value, "final": 1 - value}
    elif key in base and key != "experiment_id":
      base[key] = value
    else:
      raise ValueError(f"Unknown search parameter {key}")
  return Experiment.from_dict(base)


def _rank(item):
  metrics = item["metrics"]["overall_selection_only"]["micro"]
  return (metrics["per"], metrics["insertion_rate"], sha256_json(item["experiment"]))


class Workflow:
  def __init__(self, args):
    self.args = args
    self.config = load_toml(args.config)
    self.root = Path(args.output or self.config["output_root"]) / args.mode
    self.synthetic = args.synthetic or (
      args.mode == "smoke" and not args.recipe and not self.config.get("recipe")
    )
    recipe = args.recipe or self.config.get("recipe")
    self.recipe = Path(os.path.expandvars(recipe)) if recipe else None
    self.device = args.device if args.dry_run else resolve_device(args.device)
    self.settings = self.config.get("cache", {})
    self.seed = self.config.get("seed", 3001)
    self.mode_settings = self.config.get(args.mode, {})
    self.matrix = named_experiments()
    for name, overrides in self.config.get("experiments", {}).items():
      if name not in self.matrix or name in {"A0", "A10"}:
        raise ValueError(f"Cannot override experiment {name!r}")
      self.matrix[name] = _expand(self.matrix[name], overrides)
    self.selected = set(
      args.experiment or self.config.get("experiment_ids", self.matrix)
    )
    if "A4" in self.selected:
      self.selected.remove("A4")
      self.selected.update(("A4-4", "A4-8", "A4-12"))
    if self.selected - self.matrix.keys():
      raise ValueError("Unknown experiment ID")
    self.selected.add("A0")

  def data(self, stage):
    return _load(self.root / f"{stage}.json")

  def records_cache(self, split):
    records = self.data("prepare")["partitions"][split]
    cache = _cache(
      self.root / "logits", self.data("extract")["identity"], self.settings
    )
    return records, cache

  def preflight(self):
    if not self.synthetic and self.recipe is None:
      raise ValueError("A real run requires the verified Phase 3 corpus recipe")
    if not self.synthetic and not self.recipe.is_file():
      raise ValueError(f"Corpus recipe is missing: {self.recipe}")
    retained = set(self.settings.get("heads", ("4", "8", "12", "final")))
    required = {
      head
      for name in self.selected - {"A10"}
      for head in self.matrix[name].decode_heads
      if name != "A9" or self.config.get("gating", {}).get("enabled", True)
    }
    unavailable = sorted(required - retained)
    if unavailable:
      raise ValueError(
        f"Retain these cache heads for the requested matrix: {unavailable}"
      )
    free = shutil.disk_usage(self.root).free
    if free < self.settings.get("minimum_free_bytes", 0):
      raise ValueError("Insufficient free space for configured cache reserve")
    snapshot_path = None
    if not self.synthetic:
      from huggingface_hub import snapshot_download

      from src.models.phoneticxeus import MODEL_ID, MODEL_REVISION

      snapshot = Path(
        snapshot_download(
          MODEL_ID,
          revision=MODEL_REVISION,
          local_files_only=True,
          cache_dir=self.config.get("huggingface_cache"),
        )
      )
      if (
        not all(
          (snapshot / name).is_file()
          for name in (
            "config.json",
            "ipa_vocab.json",
            "model.safetensors",
            "modeling_phoneticxeus.py",
          )
        )
        or not (snapshot / "pxeus").is_dir()
      ):
        raise ValueError("The pinned offline PhoneticXEUS snapshot is incomplete")
      snapshot_path = str(snapshot)
    return {
      "synthetic": self.synthetic,
      "offline": True,
      "device": self.device,
      "source": source_identity(self.synthetic),
      "torch": torch.__version__,
      "free_bytes": free,
      "snapshot_path": snapshot_path,
    }

  def prepare(self):
    rows, inputs = (
      (mock_rows(), []) if self.synthetic else load_verified_corpus(self.recipe)
    )
    partitions, exclusions = split_development(
      rows,
      seed=self.seed,
      fraction=self.config.get("calibration_fraction", 0.5),
      limit=self.mode_settings.get("max_examples_per_cohort"),
    )
    return {
      "synthetic": self.synthetic,
      "inputs": inputs,
      "partitions": partitions,
      "seed": self.seed,
      "excluded": exclusions,
      "protected_membership_sha256": sha256_json(
        sorted(
          row["utt_id"]
          for row in rows
          if row["source_kind"] in {"protect", "recovered"}
        )
      ),
      "membership": {
        split: {"sha256": sha256_json(items), "recordings": _recordings(items)}
        for split, items in partitions.items()
      },
      "pretrained_exposure": self.config.get("pretrained_exposure", "unknown"),
    }

  def estimate(self):
    durations = [
      row["duration_sec"]
      for items in self.data("prepare")["partitions"].values()
      for row in items
    ]
    bound = estimate_logit_storage(
      durations,
      4 if self.synthetic else self.settings.get("estimated_vocabulary_size", 1024),
      len(self.settings.get("heads", ("4", "8", "12", "final"))),
      self.settings.get("estimated_stride_sec", 0.02),
      self.settings.get("dtype", "float32"),
    )
    return {
      "examples": len(durations),
      "estimated_bytes": bound,
      "exact_geometry_checked_before_forward": True,
      "maximum_cache_bytes": self.settings.get("maximum_bytes"),
    }

  def extract(self):
    records = sum(self.data("prepare")["partitions"].values(), [])
    return extract(
      records,
      self.root / "logits",
      self.settings,
      device=self.device,
      synthetic=self.synthetic,
      config=self.config,
    )

  def _measure(self, experiment, records, cache, gate=None):
    rows = _decode(records, cache, experiment, gate)
    metrics = _metrics(rows)
    profile = _profile(rows)
    return {
      "experiment": asdict(experiment),
      "metrics": metrics,
      "profile": profile,
      "confidence_threshold": _threshold(
        rows,
        self.config.get("confidence_thresholds", [0.25, 0.5, 0.75, 0.9]),
        self.config.get("maximum_selective_phone_risk", 0.2),
      ),
    }

  def _admissible(self, item):
    micro = item["metrics"]["overall_selection_only"]["micro"]
    baseline = self.data("baseline")["selected"]["A0"]
    limits = self.config.get("selection", {})
    baseline_micro = baseline["metrics"]["overall_selection_only"]["micro"]
    insertion = limits.get("maximum_insertion_increase_pp")
    cost_ratio = limits.get("maximum_decoder_cost_ratio")
    return (
      micro["per"] is not None
      and (
        insertion is None
        or micro["insertion_rate"] <= baseline_micro["insertion_rate"] + insertion
      )
      and (
        cost_ratio is None
        or item["profile"].get("decoder_rtf", np.inf)
        <= cost_ratio * baseline["profile"].get("decoder_rtf", 0)
      )
    )

  def search(self, names):
    records, cache = self.records_cache("calibration")
    trials, selected = {}, {}
    for name in names:
      if name not in self.selected:
        continue
      spec = self.config.get("search", {}).get(name, {})
      grid = grid_candidates(
        spec,
        seed=self.seed,
        budget=self.mode_settings.get("maximum_trials_per_experiment"),
      )
      trials[name] = []
      for values in grid:
        experiment = _expand(self.matrix[name], values)
        result = self._measure(experiment, records, cache)
        result["admissible"] = name == "A0" or self._admissible(result)
        trials[name].append(result)
      # Keep each named comparison even when its best candidate exceeds a constraint.
      selected[name] = min(
        [row for row in trials[name] if row["admissible"]] or trials[name], key=_rank
      )
    return {"trials": trials, "selected": selected, "seed": self.seed}

  def baseline(self):
    return self.search(("A0",))

  def calibrate(self):
    return self.search(("A1", "A2", "A3"))

  def static_fusion(self):
    return self.search(("A4-4", "A4-8", "A4-12", "A5", "A6", "A7"))

  def adaptive_fusion(self):
    return self.search(("A8",))

  def train_gate(self):
    if "A9" not in self.selected or not self.config.get("gating", {}).get(
      "enabled", True
    ):
      return {"status": "disabled", "selected": {}}
    records, cache = self.records_cache("calibration")
    experiment = self.matrix["A9"]
    settings = {**self.config.get("gating", {}), **self.mode_settings.get("gating", {})}
    if (
      experiment.head_calibration
      or experiment.calibration != self.matrix["A0"].calibration
    ):
      raise ValueError("Trainable gate training currently requires uncalibrated inputs")
    trials = []
    for override in settings.get("candidates", [{}]):
      gate = train_gate(
        records,
        cache,
        tuple(cache.identity["vocabulary"]),
        cache.identity["blank_id"],
        experiment.heads,
        {**settings, **override},
        self.device,
        self.seed,
      )
      if gate["status"] != "trained":
        trials.append({"gate": gate})
        continue
      item = self._measure(experiment, records, cache, gate)
      item["admissible"] = self._admissible(item)
      trials.append({**item, "gate": gate})
    trained = [row for row in trials if "metrics" in row]
    if not trained:
      return {"status": "no_valid_targets", "trials": trials, "selected": {}}
    winner = min([row for row in trained if row["admissible"]] or trained, key=_rank)
    return {"status": "trained", "trials": trials, "selected": {"A9": winner}}

  def select(self):
    selection = {}
    for stage in (
      "baseline",
      "calibrate",
      "static_fusion",
      "adaptive_fusion",
      "train_gate",
    ):
      selection.update(self.data(stage)["selected"])
    beam_trials = []
    if "A10" in self.selected:
      records, cache = self.records_cache("calibration")
      options = self.config.get("selection", {})
      ordered = sorted(
        (item for item in selection.values() if item["admissible"]), key=_rank
      )[: options.get("beam_finalists", 3)]
      for item in ordered:
        for width in options.get("beam_widths", [3, 8]):
          experiment = replace(
            Experiment.from_dict(item["experiment"]),
            experiment_id="A10",
            decoder="beam",
            beam_width=width,
            token_prune=options.get("token_prune", 10),
          )
          trial = self._measure(experiment, records, cache, item.get("gate"))
          trial["admissible"] = self._admissible(trial)
          trial["parent_experiment_id"] = item["experiment"]["experiment_id"]
          if "gate" in item:
            trial["gate"] = item["gate"]
          beam_trials.append(trial)
      if beam_trials:
        selection["A10"] = min(
          [row for row in beam_trials if row["admissible"]] or beam_trials, key=_rank
        )
    winner = min((item for item in selection.values() if item["admissible"]), key=_rank)
    return {
      "partition": "calibration",
      "seed": self.seed,
      "calibration_membership": self.data("prepare")["membership"]["calibration"],
      "selected": winner,
      "matrix": selection,
      "beam_calibration_trials": beam_trials,
    }

  def development(self):
    selection = self.data("select")
    records, cache = self.records_cache("development")
    result = {}
    baseline = _decode(records, cache, self.matrix["A0"], detailed=True)
    for name, item in selection["matrix"].items():
      rows = (
        _decode(
          records,
          cache,
          Experiment.from_dict(item["experiment"]),
          item.get("gate"),
          detailed=True,
        )
        if name != "A0"
        else baseline
      )
      result[name] = {
        "experiment": item["experiment"],
        "cohorts": summarize_rows(
          rows,
          None if name == "A0" else baseline,
          repetitions=self.mode_settings.get("bootstrap_repetitions", 200),
          seed=self.seed,
          threshold=item["confidence_threshold"],
        ),
        "profile": _profile(rows),
        "additional_trainable_parameters": item.get("gate", {}).get("parameters", 0),
      }
    return {
      "selection_partition": "calibration",
      "independent_evaluation_partition": "development",
      "model_and_cache": cache.identity,
      "synthetic": self.synthetic,
      "membership": self.data("prepare")["membership"],
      "seed": self.seed,
      "selected": selection["selected"],
      "development_results": result,
    }

  def profile(self):
    report = self.data("development")
    extraction = self.data("extract")
    baseline_mean = (
      report["development_results"]["A0"]["profile"].get("decoder", {}).get("mean_sec")
    )
    timings = {}
    for name, item in report["development_results"].items():
      mean = item["profile"].get("decoder", {}).get("mean_sec")
      timings[name] = {
        **item["profile"],
        "additional_trainable_parameters": item["additional_trainable_parameters"],
        "decoder_mean_sec_minus_A0": (
          mean - baseline_mean
          if mean is not None and baseline_mean is not None
          else None
        ),
      }
    live = None
    if not self.synthetic:
      records = self.data("prepare")["partitions"]["development"]
      live = profile_end_to_end(
        records[: self.mode_settings.get("live_profile_examples", 10)],
        report["selected"],
        device=self.device,
        config=self.config,
      )
    return {
      "extraction": {
        key: value for key, value in extraction.items() if key != "identity"
      },
      "decoder_timings": timings,
      "live_end_to_end": live,
      "encoder_truncated": False,
      "gpu_peak_scope": "extraction including resident model",
    }

  def synthesis(self):
    report = self.data("development")
    selected = report["selected"]["experiment"]["experiment_id"]
    run_type = (
      "synthetic workflow verification" if self.synthetic else "independent development"
    )
    lines = [
      "# Phase 3A decoder study",
      "",
      f"Run type **{run_type}**.",
      f"Calibration selected **{selected}** by micro PER under the stated constraints.",
      "Each cohort compares independent development results with its A0 baseline.",
      "",
      "| Cohort | Run | PER % | Δ PER pp | Δ del pp | Δ ins pp | Observation |",
      "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    candidates = []
    for name, item in report["development_results"].items():
      for cohort, summary in item["cohorts"].items():
        base = report["development_results"]["A0"]["cohorts"][cohort]["micro"]
        current = summary["micro"]
        dp = current["per"] - base["per"]
        dd = current["deletion_rate"] - base["deletion_rate"]
        di = current["insertion_rate"] - base["insertion_rate"]
        ci = summary.get("paired_micro_per_minus_A0", {})
        label = "baseline"
        if name != "A0":
          upper = ci["ci95_high"]
          label = (
            "lower PER (paired interval below zero)"
            if upper is not None and upper < 0
            else "lower point PER"
            if dp < 0
            else "no point PER improvement"
          )
          if dd < 0 < di:
            label += ", fewer deletions and more insertions"
          if upper is not None and upper < 0:
            candidates.append({"experiment": name, "cohort": cohort})
        lines.append(
          f"| {cohort} | {name} | {current['per']:.2f} | {dp:+.2f} | "
          f"{dd:+.2f} | {di:+.2f} | {label} |"
        )
    if self.synthetic:
      candidates = []
      lines += [
        "",
        "Mock outputs verify the workflow. Recognition effects require real data.",
      ]
    else:
      lines += [
        "",
        "Phase 3B candidates with a paired interval below zero: "
        + (
          ", ".join(f"{row['experiment']} ({row['cohort']})" for row in candidates)
          or "none"
        )
        + ".",
      ]
    atomic_write_text(self.root / "phase3_report.md", "\n".join(lines) + "\n")
    figure = self.root / "confidence.svg"
    has_figure = confidence_figure(report, figure)
    return {
      **report,
      "computational_profile": self.data("profile"),
      "phase3b_followup_candidates": candidates,
      "confidence_figure": figure.name if has_figure else None,
    }

  def lock_test(self):
    if self.synthetic or not self.args.locked_config:
      raise ValueError("Locking requires a real development run and --locked-config")
    path = Path(self.args.locked_config)
    if path.exists():
      raise FileExistsError(f"Lock already exists: {path}")
    report = self.data("development")
    lock = {
      "schema": "phase3-locked-test-v1",
      "source": source_identity(False),
      "config_sha256": file_sha256(self.args.config),
      "development_report_sha256": file_sha256(self.root / "development.json"),
      "development_membership": report["membership"],
      "protected_membership_sha256": self.data("prepare")[
        "protected_membership_sha256"
      ],
      "frozen_inputs": [
        item
        for item in self.data("prepare")["inputs"]
        if item["kind"] in {"protect", "recovered"}
      ],
      "codec": report["model_and_cache"],
      "selected": report["selected"],
      "code_sha256": self.code_sha256,
      "seed": self.seed,
    }
    atomic_write_json(path, lock)
    return {"path": str(path), "sha256": file_sha256(path)}

  def locked_test(self):
    if (
      self.synthetic
      or not self.recipe
      or not self.args.locked_config
      or not self.args.locked_sha256
    ):
      raise ValueError("Supply a real recipe, --locked-config and --locked-sha256")
    path = Path(self.args.locked_config)
    if file_sha256(path) != self.args.locked_sha256:
      raise ValueError("Locked configuration checksum mismatch")
    lock = _load(path)
    if (
      lock.get("schema") != "phase3-locked-test-v1"
      or lock["source"] != source_identity(False)
      or lock["config_sha256"] != file_sha256(self.args.config)
      or lock["code_sha256"] != self.code_sha256
      or lock["codec"]["device"] != self.device
    ):
      raise ValueError(
        "Locked test requires the selected model, device, config and code"
      )
    verified, hashes = load_verified_corpus(self.recipe, frozen_only=True)
    if (
      hashes != lock["frozen_inputs"]
      or sha256_json(sorted(row["utt_id"] for row in verified))
      != lock["protected_membership_sha256"]
    ):
      raise ValueError(
        "Frozen inputs differ from the exact protected development inputs"
      )
    records = []
    for row in verified:
      if row["source_kind"] == "protect":
        if not row["reference_ipa"] or "<unk" in row["reference_ipa"].casefold():
          continue
        # The original labeled parent membership and reference are immutable.
        from src.evaluation.ipa import segment_phones

        rows = [
          {
            **{
              key: row[key]
              for key in (
                "utt_id",
                "audio_path",
                "audio_sha256",
                "recording_id",
                "language",
                "duration_sec",
                "source_sample_rate",
              )
            },
            "reference": segment_phones(row["reference_ipa"]),
            "cohort": "full_utterance",
          }
        ]
      else:
        rows = examples(row)
      records.extend(
        {**item, "recording_cluster": row["source_recording_sha256"]}
        for item in rows
        if item["reference"]
      )
    settings = {
      **self.settings,
      "heads": lock["codec"]["heads"],
      "dtype": lock["codec"]["dtype"],
    }
    cache_root = self.root / "locked_test_logits"
    extraction = extract(
      records,
      cache_root,
      settings,
      device=self.device,
      synthetic=False,
      config=self.config,
    )
    codec = extraction["identity"]
    for key in (
      "vocabulary",
      "blank_id",
      "model_rate",
      "stride_samples",
      "receptive_field_samples",
    ):
      if codec[key] != lock["codec"][key]:
        raise RuntimeError(f"Frozen evaluation has different codec {key}")
    cache = _cache(cache_root, codec, settings)
    item = lock["selected"]
    a0 = _decode(records, cache, self.matrix["A0"], detailed=True)
    scored = _decode(
      records,
      cache,
      Experiment.from_dict(item["experiment"]),
      item.get("gate"),
      detailed=True,
    )
    return {
      "lock_sha256": self.args.locked_sha256,
      "selected": item["experiment"],
      "model_and_cache": codec,
      "original_frozen_members": len(verified),
      "missing_reference_excluded": len(verified) - len(records),
      "A0": summarize_rows(a0, include_confidence=False),
      "selected_results": summarize_rows(
        scored,
        a0,
        seed=lock["seed"],
        include_confidence=False,
        repetitions=self.mode_settings.get("bootstrap_repetitions", 200),
      ),
    }

  @property
  def code_sha256(self):
    sources = sorted(Path(__file__).parent.glob("*.py"))
    sources.extend(
      Path(__file__).parents[1] / path
      for path in (
        "models/phoneticxeus.py",
        "probes/corpus.py",
        "evaluation/metrics.py",
        "datasets/partial_reference.py",
        "evaluation/ipa.py",
        "evaluation/alignment.py",
      )
    )
    return sha256_json([(path.name, file_sha256(path)) for path in sources])

  def external_identity(self):
    if self.synthetic or not self.recipe or not self.recipe.is_file():
      return []
    recipe = load_toml(self.recipe)
    paths = [self.recipe]
    for source in recipe["sources"]:
      if self.args.stage == ["locked_test"] and source["kind"] == "archive":
        continue
      for key in ("manifest", "supervision", "lineage", "partial", "frozen_parent"):
        if key in source:
          paths.append(
            self.recipe.parent / Path(os.path.expandvars(source[key])).expanduser()
          )
    return [
      (str(path), file_sha256(path) if path.is_file() else None) for path in paths
    ]

  def run(self):
    stages = STAGES | TEST_STAGES
    names = self.args.stage or list(STAGES)
    if set(names) - stages.keys() or len(names) != len(set(names)):
      raise ValueError("Unknown or duplicate workflow stage")
    if "locked_test" in names and names != ["locked_test"]:
      raise ValueError(
        "Locked-test evaluation requires a separate, explicit invocation"
      )
    if self.args.dry_run:
      return {
        "dry_run": True,
        "output": str(self.root),
        "synthetic": self.synthetic,
        "device": self.device,
        "stages": {name: stages[name] for name in names},
        "experiments": sorted(self.selected),
        "recipe": str(self.recipe),
      }
    self.root.mkdir(parents=True, exist_ok=True)
    state_path = self.root / "workflow_state.json"
    progress_path = self.root / "progress.jsonl"
    external = self.external_identity()
    code_sha = self.code_sha256
    with _exclusive_lock(self.root / ".workflow.lock"):
      state = _load(state_path) if state_path.is_file() else {}
      shared = {
        "config": file_sha256(self.args.config),
        "code": code_sha,
        "mode": self.args.mode,
        "synthetic": self.synthetic,
        "device": self.device,
        "external": external,
      }

      def fingerprint(name):
        return sha256_json(
          {
            **shared,
            "stage": name,
            "experiments": sorted(self.selected)
            if name not in {"preflight", "prepare", "estimate", "extract"}
            else [],
            "dependencies": {
              dep: state.get(dep, {}).get("sha256") for dep in stages[name]
            },
            "locked_config": self.args.locked_config if name in TEST_STAGES else None,
            "locked_sha256": self.args.locked_sha256 if name == "locked_test" else None,
          }
        )

      def valid(name):
        path = self.root / f"{name}.json"
        prior = state.get(name, {})
        return (
          path.is_file()
          and prior.get("fingerprint") == fingerprint(name)
          and prior.get("sha256") == file_sha256(path)
          and (
            name != "synthesis"
            or (
              (self.root / "phase3_report.md").is_file()
              and prior.get("markdown_sha256")
              == file_sha256(self.root / "phase3_report.md")
              and (
                not prior.get("confidence_svg_sha256")
                or (
                  (self.root / "confidence.svg").is_file()
                  and prior["confidence_svg_sha256"]
                  == file_sha256(self.root / "confidence.svg")
                )
              )
            )
          )
          and all(valid(dep) for dep in stages[name])
        )

      statuses = {}
      for name in names:
        if not all(valid(dep) for dep in stages[name]):
          raise ValueError(
            f"{name} has missing or stale inputs. Run its dependency stages first."
          )
        if self.args.resume and name not in {"extract", *TEST_STAGES} and valid(name):
          statuses[name] = "resumed"
          _progress(progress_path, name, "resumed")
          continue
        started = perf_counter()
        _progress(progress_path, name, "started")
        try:
          prior_valid = name == "extract" and valid(name)
          result = getattr(self, name)()
          # Preserve stage identity when every shard verified and no work was redone.
          if (
            prior_valid
            and not result["forward_calls_this_invocation"]
            and not result["failures"]
          ):
            statuses[name] = "resumed"
            _progress(
              progress_path,
              name,
              "resumed",
              verified_examples=result["resumed_examples"],
            )
            continue
          path = self.root / f"{name}.json"
          atomic_write_json(path, result)
          state[name] = {"sha256": file_sha256(path), "fingerprint": fingerprint(name)}
          if name == "synthesis":
            state[name]["markdown_sha256"] = file_sha256(self.root / "phase3_report.md")
            if result["confidence_figure"]:
              state[name]["confidence_svg_sha256"] = file_sha256(
                self.root / "confidence.svg"
              )
          atomic_write_json(state_path, state)
          statuses[name] = "completed"
          _progress(progress_path, name, "completed", seconds=perf_counter() - started)
        except (Exception, KeyboardInterrupt) as exc:
          _progress(progress_path, name, "failed", error=f"{type(exc).__name__}: {exc}")
          raise
    return {"output": str(self.root), "synthetic": self.synthetic, "stages": statuses}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", default="configs/phase3/workflow.toml")
  parser.add_argument("--mode", choices=("smoke", "pilot", "full"), default="smoke")
  parser.add_argument("--recipe")
  parser.add_argument("--output")
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--synthetic", action="store_true")
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("--resume", action="store_true")
  parser.add_argument("--stage", action="append", choices=tuple(STAGES | TEST_STAGES))
  parser.add_argument("--experiment", action="append")
  parser.add_argument("--locked-config")
  parser.add_argument("--locked-sha256")
  args = parser.parse_args()
  print(json.dumps(Workflow(args).run(), indent=2))


if __name__ == "__main__":
  main()
