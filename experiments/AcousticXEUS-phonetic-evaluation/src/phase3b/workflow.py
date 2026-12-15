"""Reproducible Phase 3B prepare-to-report experiment workflow."""

from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
import platform
import resource
import shutil
import sys
from collections import Counter, OrderedDict, defaultdict, deque
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, time

import numpy as np
import soundfile as sf
import torch

from src.artifacts import atomic_write_json, atomic_write_text, sha256_json
from src.config import file_sha256, load_toml
from src.datasets.partial_reference import Interval, known_runs
from src.evaluation.metrics import aggregate, token_metrics
from src.evaluation.statistical_tests import paired_bootstrap_difference
from src.phase3.corpus import examples, linked_components, load_verified_corpus
from src.phase3.decoding import greedy_decode
from src.phase3.experiments import decode_experiment
from src.phase3.extraction import _audio
from src.phase3.training import infer_gate, restore_gate
from src.representations.alignment import align_to_grid

from .cache import (
  RepresentationCache,
  RepresentationStorageLimit,
  StreamingRepresentations,
  estimate_representation_storage,
)
from .data import CachedSequenceDataset, collate_sequences, forward_batch
from .eligibility import (
  admit_training,
  cohort_summary,
  evaluation_sample,
  supervision_findings,
)
from .evaluation import _to_device, evaluate_model, language_deltas, recognition_summary
from .experiments import EXPERIMENTS, select_experiments
from .model import Phase3BModel
from .references import (
  REFERENCE_IDS,
  fused_frame_log_probabilities,
  original_logits,
  reference_artifacts,
  teacher_for,
)
from .targets import ArticulatorySchema, construct_frame_targets
from .training import (
  load_checkpoint,
  save_checkpoint,
  seed_everything,
  train_model,
  training_plan,
)

VOCABULARY = ("<blank>", "a", "n", "t͡ʃ")
BLANK_ID = 0
PARTITIONS = ("training", "selection", "calibration", "development", "protected")
STAGES = OrderedDict(
  (
    ("preflight", ()),
    ("prepare", ("preflight",)),
    ("readiness", ("prepare",)),
    ("estimate", ("prepare",)),
    ("extract", ("estimate",)),
    ("train", ("extract",)),
    ("select", ("train",)),
    ("calibrate", ("select",)),
    ("evaluate", ("calibrate",)),
    ("robustness", ("evaluate",)),
    ("profile", ("evaluate",)),
    ("synthesis", ("robustness", "profile")),
  )
)


@contextmanager
def exclusive_lock(path: Path):
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("a+") as handle:
    try:
      fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
      raise RuntimeError(f"Phase 3B output is already locked: {path.parent}") from exc
    yield


def _json(path: Path):
  return json.loads(path.read_text())


def _progress(path, stage, status, **details):
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("a", encoding="utf-8") as handle:
    handle.write(
      json.dumps({"time_unix": time(), "stage": stage, "status": status, **details})
      + "\n"
    )


def _synthetic_records(seed: int, count: int = 30):
  rng = np.random.default_rng(seed)
  cohort_names = (
    ["training"] * 12
    + ["selection"] * 5
    + ["calibration"] * 4
    + ["development"] * 6
    + ["protected"] * 3
  )
  if count != 30:
    cohort_names = ["training", "selection", "calibration", "development"] * (
      count // 4
    ) + ["training"] * (count % 4)
  phones = ("a", "n", "t͡ʃ")
  records = []
  for index, cohort in enumerate(cohort_names):
    length = 2 + index % 2
    reference = [phones[(index + offset) % len(phones)] for offset in range(length)]
    duration = 0.24 + 0.06 * length + float(rng.uniform(0, 0.02))
    width = duration / length
    intervals = [
      {
        "kind": "known",
        "phone": phone,
        "start_sec": offset * width,
        "end_sec": (offset + 1) * width,
      }
      for offset, phone in enumerate(reference)
    ]
    records.append(
      {
        "utt_id": f"phase3b-synthetic-{index:03d}",
        "reference": reference,
        "intervals": intervals,
        "cohort": "known_span" if index % 4 == 0 else "full_utterance",
        "partition": cohort,
        "language": f"synthetic-{index % 3}",
        "recording_id": f"recording-{index:03d}",
        "recording_cluster": f"cluster-{index:03d}",
        "duration_sec": duration,
        "source_sample_rate": 16000,
        "synthetic_seed": seed + index,
      }
    )
  return records


def _attach_intervals(parent, selected):
  intervals = parent["intervals"]
  if selected["utt_id"] == parent["utt_id"]:
    return intervals
  suffix = selected["utt_id"].rsplit("::known-", 1)
  if len(suffix) != 2:
    return []
  runs = known_runs([Interval(**interval) for interval in intervals])
  run = runs[int(suffix[1])]
  origin = selected["native_crop"][0] / selected["source_sample_rate"]
  return [
    {
      **asdict(interval),
      "start_sec": max(0, interval.start_sec - origin),
      "end_sec": min(selected["duration_sec"], interval.end_sec - origin),
    }
    for interval in run
    if min(selected["duration_sec"], interval.end_sec - origin)
    > max(0, interval.start_sec - origin)
  ]


def _real_records(recipe: Path, seed: int):
  rows, identities = load_verified_corpus(recipe)
  partitions = {name: [] for name in PARTITIONS}
  parents_by_partition = {name: set() for name in PARTITIONS}
  isolation = defaultdict(list)
  protected_parents = []
  audit = Counter()
  previous_exclusions = Counter()
  dispositions = Counter()
  for row in rows:
    if row.get("requested_partition") == "train":
      findings, reasons = supervision_findings(row)
      audit.update({key: int(value) for key, value in findings.items()})
      if not findings["previous_policy_full_utterance"]:
        previous_exclusions[
          "+".join(reasons) or "same_native_sample_timestamp_rounding"
        ] += 1
  for component in linked_components(rows):
    protected = any(
      row["source_kind"] in {"protect", "recovered"}
      or row.get("requested_partition") == "test"
      for row in component
    )
    cluster = sha256_json(sorted({row["source_recording_sha256"] for row in component}))
    component_languages = sorted({row["language"] for row in component})
    if protected:
      target = "protected"
      parents = [
        row for row in component if row["source_kind"] in {"protect", "recovered"}
      ]
      protected_parents.extend(
        {"utt_id": row["utt_id"], "recording_cluster": cluster} for row in parents
      )
    else:
      development = [
        row for row in component if row.get("requested_partition") != "train"
      ]
      parents = development or component
      target = (
        ("selection", "calibration", "development")[
          int(sha256_json([seed, cluster]), 16) % 3
        ]
        if development
        else "training"
      )
    if target != "training":
      isolation["protected_link" if protected else "development_link"].extend(
        {**row, "recording_cluster": cluster}
        for row in component
        if row.get("requested_partition") == "train"
      )
    parents_by_partition[target].update(row["utt_id"] for row in parents)
    for parent in parents:
      candidate = {**parent, "recording_cluster": cluster}
      if target == "training":
        _, reasons = supervision_findings(parent)
        selected_examples = examples(
          candidate, force_known_spans=bool(reasons), verified_coverage=not reasons
        )
        disposition = (
          "no_usable_span"
          if not selected_examples
          else "converted_to_known_spans"
          if reasons
          else "full_utterance"
        )
        dispositions[(disposition, "+".join(reasons) or "verified_complete")] += 1
      else:
        selected_examples = examples(candidate)
      for selected in selected_examples:
        partitions[target].append(
          {
            **selected,
            "parent_utt_id": parent["utt_id"],
            "native_sample_count": (
              parent["source_end_sample"] - parent["source_start_sample"]
              if "source_end_sample" in parent and "source_start_sample" in parent
              else None
            ),
            "partition": target,
            "component_languages": component_languages,
            "intervals": _attach_intervals(parent, selected),
          }
        )
  records = [item for values in partitions.values() for item in values]
  lost = [row for group in isolation.values() for row in group]
  parents_by_partition["training"].update(row["utt_id"] for row in lost)
  isolation_report = {
    "training_utterances_before_isolation": len(parents_by_partition["training"]),
    "training_utterances_lost": len({row["utt_id"] for row in lost}),
    "training_audio_hours_lost": sum(row["duration_sec"] for row in lost) / 3600,
    "training_recording_clusters_lost": len({row["recording_cluster"] for row in lost}),
    "by_reason": {
      reason: {
        "utterances": len({row["utt_id"] for row in group}),
        "audio_hours": sum(row["duration_sec"] for row in group) / 3600,
      }
      for reason, group in sorted(isolation.items())
    },
  }
  return (
    sorted(records, key=lambda row: sha256_json([seed, row["utt_id"]])),
    identities,
    parents_by_partition,
    isolation_report,
    protected_parents,
    {
      "archive_findings": dict(audit),
      "previous_full_utterance_policy": {
        "admitted": audit["previous_policy_full_utterance"],
        "excluded": sum(previous_exclusions.values()),
        "excluded_by_reason_combination": dict(sorted(previous_exclusions.items())),
      },
      "isolated_parent_dispositions": [
        {"disposition": action, "reason": reason, "parents": count}
        for (action, reason), count in sorted(dispositions.items())
      ],
    },
  )


def _representative_records(records, frame_counts, count, seed):
  strata = defaultdict(list)
  for row in records:
    if frame_counts[row["utt_id"]] > 0:
      duration = row["duration_sec"]
      bucket = 0 if duration < 0.5 else 1 if duration < 2 else 2
      strata[row["partition"], row["language"], row["cohort"], bucket].append(row)
  queues = deque(
    deque(sorted(strata[key], key=lambda row: sha256_json([seed, row["utt_id"]])))
    for key in sorted(strata, key=lambda key: sha256_json([seed, key]))
  )
  selected = []
  while queues and len(selected) < count:
    group = queues.popleft()
    selected.append(group.popleft())
    if group:
      queues.append(group)
  return selected


def _mock_features(record, dimensions, vocabulary):
  rng = np.random.default_rng(record["synthetic_seed"])
  frames = max(8, int(record["duration_sec"] / 0.02))
  timestamps = (np.arange(frames) + 0.5) * record["duration_sec"] / frames
  token_ids = np.full(frames, BLANK_ID, dtype=int)
  for interval in record["intervals"]:
    selected = (timestamps >= interval["start_sec"]) & (
      timestamps < interval["end_sec"]
    )
    indices = np.flatnonzero(selected)
    if len(indices):
      token_ids[indices] = vocabulary.index(interval["phone"])
      token_ids[indices[-1]] = BLANK_ID
  base = np.eye(len(vocabulary), dtype=np.float32)[token_ids]
  representations = {}
  for number, (name, dimension) in enumerate(dimensions.items()):
    matrix = rng.normal(0, 0.4, size=(len(vocabulary), dimension)).astype(np.float32)
    columns = min(dimension, len(vocabulary))
    matrix[: len(vocabulary), :columns] += np.eye(len(vocabulary), dtype=np.float32)[
      :, :columns
    ] * (1.8 - number * 0.15)
    representations[name] = base @ matrix + rng.normal(
      0, 0.08 + number * 0.02, size=(frames, dimension)
    ).astype(np.float32)
  logits = base * 4 + rng.normal(0, 0.7, size=base.shape)
  layer12 = base * 3.5 + rng.normal(0, 0.6, size=base.shape)
  if int(record["utt_id"].rsplit("-", 1)[-1]) % 7 == 0:
    logits[:, BLANK_ID] += 4
  representations["final"][:, : len(vocabulary)] = logits
  return (
    representations,
    logits.astype(np.float32),
    layer12.astype(np.float32),
    timestamps,
  )


def _baseline_evaluation(records, cache, vocabulary, blank_id, control=None):
  rows = []
  if control is not None:
    experiment, gate_artifact = control
    gate = restore_gate(gate_artifact) if gate_artifact else None
  for record in records:
    item = cache.read(record["utt_id"])
    logits = {
      name: values[item["valid_mask"]]
      for name, values in original_logits(item["targets"]).items()
    }
    if control is None:
      decoded = greedy_decode(logits["final"], tuple(vocabulary), blank_id)
    else:
      decoded, _ = decode_experiment(
        logits,
        tuple(vocabulary),
        blank_id,
        experiment,
        duration_sec=record["duration_sec"],
        trainable_weights=infer_gate(
          gate,
          logits,
          blank_id,
          record["duration_sec"],
          gate_artifact.get("smoothing_radius", 0),
        )
        if gate is not None
        else None,
      )
    metrics = token_metrics(record["reference"], list(decoded.tokens), features=True)
    rows.append(
      {
        **metrics,
        "utt_id": record["utt_id"],
        "recording_cluster": record["recording_cluster"],
        "language": record.get("language", "unknown"),
        "cohort": record.get("cohort", "full_utterance"),
      }
    )
  return {**recognition_summary(rows, vocabulary, blank_id), "rows": rows}


@torch.inference_mode()
def _verify_initial_head(model, dataset, vocabulary, blank_id, a7=None):
  model.eval()
  for index in range(len(dataset)):
    item = dataset[index]
    if not item["valid_mask"].any():
      continue
    batch = collate_sequences([item], inference=True)
    mask = batch["mask"]
    adapted = forward_batch(model, batch)["ipa_logits"][mask]
    original = batch["frame_targets"].get(
      "residual_base_logits", batch["frame_targets"]["original_final_logits"]
    )[mask]
    if model.head_strategy == "residual":
      if not torch.equal(adapted, original):
        raise RuntimeError("Zero-initialized residual changed pretrained logits")
    else:
      torch.testing.assert_close(adapted, original, rtol=1e-4, atol=1e-4)
    if (
      greedy_decode(adapted.numpy(), vocabulary, blank_id).tokens
      != greedy_decode(original.numpy(), vocabulary, blank_id).tokens
    ):
      raise RuntimeError("Initial CTC head changed pretrained predictions")
    if a7 is not None:
      decoded, _ = decode_experiment(
        original_logits(item["targets"]),
        vocabulary,
        blank_id,
        a7,
        valid_mask=item["valid_mask"],
        duration_sec=item["record"]["duration_sec"],
      )
      actual = greedy_decode(adapted.numpy(), vocabulary, blank_id)
      if actual.frame_token_ids != decoded.frame_token_ids:
        raise RuntimeError("Initial residual predictions differ from exact saved A7")
    return True
  raise ValueError("Initial CTC head validation needs a nonempty frame sequence")


class Workflow:
  model_class = Phase3BModel
  stages = STAGES
  report_filename = "phase3b_report.md"
  refresh_stages = {"extract"}
  load_workflow_config = staticmethod(load_toml)

  def __init__(self, args):
    self.args = args
    self.config_path = Path(args.config).resolve()
    self.config = self.load_workflow_config(self.config_path)
    self.mode = args.mode
    self.mode_settings = self.config.get(self.mode, {})
    self.synthetic = args.synthetic or bool(self.mode_settings.get("synthetic", False))
    output = Path(args.output or self.config.get("output_root", "experiments/phase3b"))
    self.root = output.resolve() if args.output else (output / self.mode).resolve()
    self.device = args.device
    self.evaluate_protected = bool(getattr(args, "evaluate_protected", False))
    self.storage_mode = getattr(args, "storage", None) or self.config["cache"].get(
      "storage", "auto"
    )
    self.backbone_forwards = Counter()
    self._recognizer = None
    self.seed = int(self.config.get("seed", 3001))
    self.diagnostic = self.mode == "diagnostic"
    self.selected = select_experiments(
      args.experiment or (["B1", "B3"] if self.diagnostic else None),
      self.config.get("ablations"),
    )
    if self.diagnostic and set(self.selected) - {"B1", "B3"}:
      raise ValueError("Diagnostic mode supports B1 and B3")
    if self.diagnostic and self.evaluate_protected:
      raise ValueError("Diagnostic mode uses training data only")
    self.references, self.reference_paths = reference_artifacts(
      self.config.get("phase3a", {}),
      synthetic=self.synthetic,
      directory=getattr(args, "phase3a_artifact_dir", None),
    )
    self.external_teacher_identity = None
    teacher = self.config.get("posterior_regularization", {})
    if (
      any(spec.posterior_regularization for spec in self.selected.values())
      and teacher.get("source") == "external"
    ):
      directory = Path(os.path.expandvars(teacher["directory"])).expanduser()
      self.external_teacher_identity = sha256_json(
        [(path.name, file_sha256(path)) for path in sorted(directory.glob("*.npz"))]
      )
    sources = sorted(Path(__file__).parent.glob("*.py")) + [
      Path(__file__).parents[1] / "phase3" / "representation_fusion.py",
      Path(__file__).parents[1] / "models" / "phoneticxeus.py",
      Path(__file__).parents[1] / "representations" / "alignment.py",
    ]
    self.code_sha256 = sha256_json(
      [
        (str(path.relative_to(Path(__file__).parents[2])), file_sha256(path))
        for path in sources
      ]
    )
    self.external_identity = []
    if not self.synthetic and args.recipe:
      recipe = Path(args.recipe).resolve()
      recipe_data = load_toml(recipe)
      paths = [recipe]
      for source in recipe_data.get("sources", []):
        for key in ("manifest", "supervision", "lineage", "partial", "frozen_parent"):
          if key in source:
            paths.append(
              (
                recipe.parent / Path(os.path.expandvars(source[key])).expanduser()
              ).resolve()
            )
      self.external_identity = [
        [str(path), file_sha256(path) if path.is_file() else None] for path in paths
      ]

  def _records(self):
    return [
      row
      for row in _json(self.root / "prepare.json")["records"]
      if row["partition"] != "protected" or self.evaluate_protected
    ]

  def _extraction_records(self):
    spans = any(spec.known_span_training for spec in self.selected.values())
    return [
      row
      for row in self._records()
      if (not self.diagnostic or row["partition"] == "training")
      and (row["partition"] != "training" or row["cohort"] == "full_utterance" or spans)
    ]

  def _required_representations(self):
    primary = ("frontend", "12", "final")
    requested = {
      representation
      for spec in self.selected.values()
      for representation in spec.representations
    }
    return tuple(
      name
      for name in ("frontend", "4", "8", "12", "final")
      if name in requested or name in primary
    )

  def _codec(self):
    return _json(self.root / "extract.json")["codec"]

  def _cache(self):
    extraction = _json(self.root / "extract.json")
    codec = extraction["codec"]
    if extraction["storage"] == "stream":
      schema = ArticulatorySchema.from_dict(
        _json(self.root / "prepare.json")["articulatory_schema"]
      )
      return StreamingRepresentations(
        self._extraction_records(),
        lambda row: self._extract_item(row, codec, schema),
        identity=codec["identity"],
        frame_counts=_json(self.root / "estimate.json")["frame_counts"],
      )
    return self._disk_cache(codec)

  def _disk_cache(self, codec):
    settings = self.config["cache"]
    return RepresentationCache(
      self.root / "representations",
      identity=codec["identity"],
      dtype=codec["dtype"],
      maximum_bytes=settings.get("maximum_bytes"),
      minimum_free_bytes=settings.get("minimum_free_bytes", 0),
      minimum_free_inodes=settings.get("minimum_free_inodes", 0),
    )

  def preflight(self):
    if self.device.startswith("cuda") and not torch.cuda.is_available():
      raise RuntimeError("CUDA was requested but is unavailable")
    usage = shutil.disk_usage(self.root.parent)
    return {
      "python": sys.version,
      "platform": platform.platform(),
      "torch": torch.__version__,
      "device": self.device,
      "cuda_available": torch.cuda.is_available(),
      "synthetic": self.synthetic,
      "free_bytes": usage.free,
      "config_sha256": file_sha256(self.config_path),
      "protected_evaluation_enabled": self.evaluate_protected,
    }

  def synthetic_records(self):
    return _synthetic_records(self.seed)

  def prepare(self):
    supervision_audit = {}
    if self.synthetic:
      records = self.synthetic_records()
      identities = [{"kind": "synthetic", "seed": self.seed}]
      parents = {
        name: {row["utt_id"] for row in records if row["partition"] == name}
        for name in PARTITIONS
      }
      protected = [
        {"utt_id": row["utt_id"], "recording_cluster": row["recording_cluster"]}
        for row in records
        if row["partition"] == "protected"
      ]
      isolation = {
        "training_utterances_before_isolation": len(parents["training"]),
        "training_utterances_lost": 0,
        "training_audio_hours_lost": 0,
        "training_recording_clusters_lost": 0,
        "by_reason": {},
      }
    else:
      if not self.args.recipe:
        raise ValueError("Real Phase 3B preparation requires --recipe")
      records, identities, parents, isolation, protected, supervision_audit = (
        _real_records(Path(self.args.recipe).resolve(), self.seed)
      )
    available = records
    if not self.evaluate_protected:
      records = [row for row in records if row["partition"] != "protected"]
    held_out = set(self.config.get("language_transfer", {}).get("held_out", []))
    if held_out:
      records = [
        row
        for row in records
        if (
          row["partition"] == "development"
          and row["language"] in held_out
          or row["partition"] == "protected"
          or row["partition"] in {"training", "selection", "calibration"}
          and held_out.isdisjoint(row.get("component_languages", [row["language"]]))
        )
      ]
    vocabulary, blank_id, spec = self._training_geometry()
    candidates = [row for row in records if row["partition"] == "training"]
    frame_counts = self._frame_counts(candidates, spec)
    selected, admission = admit_training(
      candidates,
      frame_counts,
      vocabulary,
      blank_id,
      {
        "full_utterance": self.mode_settings.get("max_train_full"),
        "known_span": self.mode_settings.get("max_train_spans"),
      },
      self.seed,
    )
    quotas = self.mode_settings.get("evaluation_limits", {})
    records = selected + [
      row
      for name in PARTITIONS[1:]
      for row in evaluation_sample(
        [item for item in records if item["partition"] == name],
        quotas.get(name, self.mode_settings.get("max_examples_per_partition")),
        self.seed,
      )
    ]
    partitions = {
      name: [row["utt_id"] for row in records if row["partition"] == name]
      for name in ("training", "selection", "calibration", "development", "protected")
    }
    for name in () if self.diagnostic else ("selection", "calibration", "development"):
      if not partitions[name]:
        raise ValueError(
          f"Preparation left an empty {name} cohort. Training isolation: {isolation}"
        )
    if held_out:
      minimum = self.config["language_transfer"].get("minimum_clusters_per_language", 2)
      for language in held_out:
        clusters = {
          row["recording_cluster"]
          for row in records
          if row["partition"] == "development" and row["language"] == language
        }
        if len(clusters) < minimum:
          raise ValueError(
            f"Insufficient independent development clusters for {language}"
          )
    if len({row["utt_id"] for row in records}) != len(records):
      raise ValueError("Duplicate Phase 3B example IDs")
    fit = set(
      partitions["training"]
      + partitions["selection"]
      + partitions["calibration"]
      + partitions["development"]
    )
    if fit & set(partitions["protected"]):
      raise RuntimeError("Protected Phase 3B identities entered a fitting cohort")
    schema = ArticulatorySchema.from_phones(
      phone
      for record in records
      if record["partition"] == "training"
      for phone in record["reference"]
    )
    partition_report = {}
    for name in PARTITIONS:
      admitted = [row for row in records if row["partition"] == name]
      candidates = [row for row in available if row["partition"] == name]
      admitted_parents = {row.get("parent_utt_id", row["utt_id"]) for row in admitted}
      phones = Counter(phone for row in admitted for phone in row["reference"])
      partition_report[name] = {
        "candidate_utterances": len(parents[name]),
        "admitted_utterances": len(admitted_parents),
        "excluded_utterances": len(parents[name] - admitted_parents),
        "admitted_examples": len(admitted),
        "admitted_examples_by_cohort": dict(
          sorted(Counter(row["cohort"] for row in admitted).items())
        ),
        "excluded_candidate_examples": len(candidates) - len(admitted),
        "independent_recording_clusters": len(
          {row["recording_cluster"] for row in admitted}
        ),
        "languages": dict(sorted(Counter(row["language"] for row in admitted).items())),
        "phone_types": len(phones),
        "phone_tokens": sum(phones.values()),
        "phone_counts": dict(sorted(phones.items())),
        "cohorts": {
          cohort: cohort_summary([row for row in admitted if row["cohort"] == cohort])
          for cohort in ("full_utterance", "known_span")
        },
        "requested_limit": quotas.get(
          name, self.mode_settings.get("max_examples_per_partition")
        )
        if name != "training"
        else None,
        "audio_hours": sum(row["duration_sec"] for row in admitted) / 3600,
        "eligible_audio_hours_before_runtime_filters": (
          sum(row["duration_sec"] for row in candidates) / 3600
        ),
      }
      if name == "training":
        full = [row for row in admitted if row["cohort"] == "full_utterance"]
        partition_report[name]["primary_training"] = {
          "admitted_utterances": len(full),
          "excluded_utterances": len(
            parents[name] - {row.get("parent_utt_id", row["utt_id"]) for row in full}
          ),
          "audio_hours": sum(row["duration_sec"] for row in full) / 3600,
        }
    return {
      "records": records,
      "partitions": partitions,
      "articulatory_schema": schema.to_dict(),
      "dataset_fingerprint": sha256_json(records),
      "source_identities": identities,
      "counts": {name: len(values) for name, values in partitions.items()},
      "partition_report": partition_report,
      "training_recording_isolation": isolation,
      "training_supervision_audit": supervision_audit,
      "training_admission": admission,
      "training_frame_counts": {
        row["utt_id"]: frame_counts[row["utt_id"]] for row in selected
      },
      "admission_vocabulary": list(vocabulary),
      "admission_blank_id": blank_id,
      "protected_identities": protected,
      "languages": sorted({row.get("language", "unknown") for row in records}),
      "phones": sorted({phone for row in records for phone in row["reference"]}),
      "duration_seconds": sum(row["duration_sec"] for row in records),
      "isolation": "connected recording/source/audio/PCM/speaker components",
      "held_out_languages": sorted(held_out),
      "pretrained_language_exposure": "unknown",
    }

  def _frozen_recognizer(self):
    if self._recognizer is None:
      from src.models.phoneticxeus import PhoneticXEUSRecognizer

      recognizer = PhoneticXEUSRecognizer.load(
        device=self.device,
        local_files_only=True,
        cache_dir=self.config.get("huggingface_cache"),
      )
      if self.device.lower() == "mps":
        # The wrapper performs one compatibility forward during MPS load.
        self.backbone_forwards["device_validation"] += 1
      self.checkpoint_sha256 = recognizer.verify_checkpoint()
      recognizer._model.requires_grad_(False).eval()
      self._recognizer = recognizer
    return self._recognizer

  def _observe(self, recognizer, samples, *, purpose="representation", **options):
    self.backbone_forwards[purpose] += 1
    return recognizer.phase3_ctc_output(samples, **options)

  def _available_disk(self):
    settings = self.config["cache"]
    usage = shutil.disk_usage(self.root)
    stats = os.statvfs(self.root)
    reserve = settings.get("minimum_free_bytes", 0)
    return {
      "free_bytes": usage.free,
      "minimum_free_bytes": reserve,
      "available_after_reserve_bytes": max(0, usage.free - reserve),
      "free_inodes": stats.f_favail if stats.f_files else None,
      "minimum_free_inodes": settings.get("minimum_free_inodes", 0),
    }

  def _training_geometry(self):
    if self.synthetic:
      return VOCABULARY, BLANK_ID, None
    recognizer = self._frozen_recognizer()
    spec = recognizer.ctc_diagnostic_spec()
    return recognizer.vocabulary, spec["blank_id"], spec

  def _frame_counts(self, records, spec):
    if self.synthetic:
      return {row["utt_id"]: max(8, int(row["duration_sec"] / 0.02)) for row in records}
    stride, field, rate = (
      spec[key]
      for key in ("stride_samples", "receptive_field_samples", "sampling_rate")
    )
    counts = {}
    for row in records:
      native_rate = row["source_sample_rate"]
      if "native_crop" in row:
        start, end = row["native_crop"]
        samples = end - start
      elif row.get("native_sample_count") is not None:
        samples = row["native_sample_count"]
      else:
        info = sf.info(row["audio_path"])
        if info.samplerate != native_rate:
          raise ValueError(f"Verified sample rate changed for {row['utt_id']}")
        samples = info.frames
      resampled = (samples * rate + native_rate - 1) // native_rate
      counts[row["utt_id"]] = max(0, 1 + (resampled - field) // stride)
    return counts

  def estimate(self):
    records = self._extraction_records()
    layers = self._required_representations()
    settings = self.config["cache"]
    spec = None
    if self.synthetic:
      dimensions = {name: settings["synthetic_dimensions"][name] for name in layers}
      vocabulary, blank_id, checkpoint = list(VOCABULARY), BLANK_ID, None
      stride = field = rate = None
    else:
      recognizer = self._frozen_recognizer()
      spec = recognizer.ctc_diagnostic_spec()
      stride, field, rate = (
        spec[key]
        for key in ("stride_samples", "receptive_field_samples", "sampling_rate")
      )
      probe = self._observe(
        recognizer,
        np.zeros(max(1600, field), dtype=np.float32),
        purpose="geometry_probe",
        representations=layers,
        heads=("4", "8", "12", "final"),
      )
      dimensions = {
        name: int(values.shape[1]) for name, values in probe.representations.items()
      }
      vocabulary, blank_id, checkpoint = (
        list(probe.vocabulary),
        probe.blank_id,
        self.checkpoint_sha256,
      )
    prepared = _json(self.root / "prepare.json")
    if "admission_vocabulary" in prepared and (
      vocabulary != prepared["admission_vocabulary"]
      or blank_id != prepared["admission_blank_id"]
    ):
      raise ValueError("Checkpoint vocabulary changed after training admission")
    frame_counts = self._frame_counts(records, spec)
    frames = sum(frame_counts.values())
    dtype = settings.get("dtype", "float32")
    size = estimate_representation_storage(
      frames,
      dimensions,
      bytes_per_value=np.dtype(dtype).itemsize,
      examples=len(records),
    )
    size["original_logit_bytes"] = frames * 4 * len(vocabulary) * 4
    schema = prepared["articulatory_schema"]
    # One int64 target per property, an int64 owner, and two float32 boundary arrays.
    size["frame_supervision_bytes"] = frames * (8 * len(schema) + 16)
    size["total_bytes"] += (
      size["original_logit_bytes"] + size["frame_supervision_bytes"]
    )
    disk = self._available_disk()
    maximum = settings.get("maximum_bytes")
    fits = (
      (maximum is None or size["total_bytes"] <= maximum)
      and size["total_bytes"] <= disk["available_after_reserve_bytes"]
      and (
        disk["free_inodes"] is None
        or 2 * len(records) + 3 <= disk["free_inodes"] - disk["minimum_free_inodes"]
      )
    )
    storage = self.storage_mode
    if storage == "auto":
      storage = "disk" if fits else "stream"
    if storage == "disk" and not fits:
      raise RepresentationStorageLimit(
        "Disk cache estimate exceeds its budget or available space "
        f"({size['total_bytes']} uncompressed bytes). "
        "Use --storage auto or --storage stream."
      )
    if storage == "stream" and dtype != "float32":
      raise ValueError("Streaming uses FP32. Set cache.dtype to float32.")

    def training_storage(count, frames):
      bounds = estimate_representation_storage(
        frames, dimensions, bytes_per_value=np.dtype(dtype).itemsize, examples=count
      )
      return {
        "examples": count,
        "frames": frames,
        "estimated_uncompressed_bytes": bounds["total_bytes"]
        + frames * (16 * len(vocabulary) + 8 * len(schema) + 16),
      }

    cohorts = {}
    for cohort, report in prepared.get("training_admission", {}).items():
      cohorts[cohort] = {
        "chosen_budget": training_storage(
          report["admitted"]["examples"], report["admitted_frames"]
        ),
        "entire_eligible_pool": training_storage(
          report["eligible"]["examples"], report["eligible_frames"]
        ),
        "extracted_examples": sum(
          row["partition"] == "training" and row["cohort"] == cohort for row in records
        ),
      }
    if cohorts:
      cohorts["combined"] = {
        scenario: training_storage(
          sum(row[scenario]["examples"] for row in cohorts.values()),
          sum(row[scenario]["frames"] for row in cohorts.values()),
        )
        for scenario in ("chosen_budget", "entire_eligible_pool")
      }
    return {
      **size,
      "estimated_uncompressed_bytes": size["total_bytes"],
      "verified_frames": frames,
      "frame_counts": frame_counts,
      "examples": len(records),
      "dimensions": dimensions,
      "vocabulary": vocabulary,
      "vocabulary_size": len(vocabulary),
      "blank_id": blank_id,
      "checkpoint_sha256": checkpoint,
      "geometry_source": "synthetic_fixture"
      if self.synthetic
      else "pinned_checkpoint_probe",
      "stride_samples": stride,
      "receptive_field_samples": field,
      "sample_rate": rate,
      "dtype": dtype,
      "maximum_bytes": maximum,
      "disk": disk,
      "storage": storage,
      "training_storage_by_cohort": cohorts,
    }

  def _extract_item(self, record, codec, schema, *, samples=None):
    if self.synthetic:
      reps, final, middle, times = _mock_features(
        record, codec["dimensions"], VOCABULARY
      )
      logits = {"4": middle, "8": middle, "12": middle, "final": final}
      mask = np.ones(len(times), dtype=bool)
    else:
      recognizer = self._frozen_recognizer()
      if self.checkpoint_sha256 != codec["identity"]["checkpoint_sha256"]:
        raise ValueError("Checkpoint identity changed since storage estimation")
      output = self._observe(
        recognizer,
        _audio(record) if samples is None else samples,
        representations=tuple(codec["dimensions"]),
        heads=("4", "8", "12", "final"),
        original_sample_rate=record["source_sample_rate"],
        original_duration_sec=record["duration_sec"],
      )
      if (
        list(output.vocabulary) != codec["vocabulary"]
        or output.blank_id != codec["blank_id"]
      ):
        raise ValueError("Pinned vocabulary changed since storage estimation")
      reps, logits, times, mask = (
        output.representations,
        output.logits,
        output.frame_timestamps_sec,
        output.valid_mask,
      )
    aligned = {}
    common = mask.copy()
    for name, values in reps.items():
      if values.shape[1] != codec["dimensions"][name]:
        raise ValueError(f"Verified representation dimension changed for {name}")
      aligned[name], valid = align_to_grid(values, times, mask, times, common)
      common &= valid
    settings = self.config.get("targets", {})
    targets = construct_frame_targets(
      times,
      record["intervals"],
      schema,
      boundary_tolerance_sec=float(settings.get("boundary_tolerance_sec", 0.02)),
      soft_boundaries=bool(settings.get("soft_boundaries", False)),
    )
    targets.update(
      original_final_logits=logits["final"],
      original_layer12_logits=logits["12"],
      original_4_logits=logits["4"],
      original_8_logits=logits["8"],
    )
    return {
      "utt_id": record["utt_id"],
      "representations": dict(sorted(aligned.items())),
      "valid_mask": common,
      "timestamps": times,
      "targets": targets,
      "metadata": {
        "duration_sec": record["duration_sec"],
        "recording_cluster": record["recording_cluster"],
        "single_backbone_forward": not self.synthetic,
      },
    }

  def _export_pretrained_head(self, codec, item):
    vocabulary = codec["vocabulary"]
    dimension = codec["dimensions"]["final"]
    if self.synthetic:
      weight = torch.eye(len(vocabulary), dimension)
      bias = torch.zeros(len(vocabulary))
    else:
      projection = self._frozen_recognizer()._model.model.ctc.ctc_lo
      if not isinstance(projection, torch.nn.Linear):
        raise ValueError("The pinned CTC projection must be a linear layer")
      weight = projection.weight.detach().float().cpu()
      bias = (
        projection.bias.detach().float().cpu()
        if projection.bias is not None
        else torch.zeros(len(vocabulary))
      )
    if weight.shape != (len(vocabulary), dimension):
      raise ValueError("Pinned CTC projection does not match final-state dimensions")
    final = torch.from_numpy(item["representations"]["final"])
    projected = torch.nn.functional.linear(final, weight, bias).numpy()
    expected = item["targets"]["original_final_logits"]
    if not np.allclose(projected, expected, rtol=1e-4, atol=1e-4):
      raise ValueError("Pinned projection does not reproduce cached final logits")
    path = self.root / "pretrained_ctc_head.pt"
    save_checkpoint(
      path,
      {
        "weight": weight,
        "bias": bias,
        "vocabulary": vocabulary,
        "blank_id": codec["blank_id"],
      },
    )
    return file_sha256(path)

  def extract(self):
    records = self._extraction_records()
    prepared = _json(self.root / "prepare.json")
    estimate = _json(self.root / "estimate.json")
    schema = ArticulatorySchema.from_dict(prepared["articulatory_schema"])
    settings = self.config["cache"]
    dtype = estimate["dtype"]
    storage = estimate["storage"]
    need_head = any(
      self.use_pinned_head_initialization(spec) for spec in self.selected.values()
    )
    if need_head and dtype != "float32":
      raise ValueError("Pretrained-head initialization requires FP32 final states")
    fp16_validation = None
    if dtype == "float16":
      validation_path = settings.get("fp16_validation_artifact")
      if not validation_path:
        raise ValueError("FP16 caching requires an explicit fp16_validation_artifact")
      validation_path = Path(os.path.expandvars(validation_path)).expanduser().resolve()
      fp16_validation = _json(validation_path)
      required = {
        "max_abs_representation_error",
        "decoding_agreement_fraction",
        "short_training_micro_per_difference",
      }
      if not required <= fp16_validation.keys():
        raise ValueError("FP16 validation artifact is missing required measurements")
      if (
        fp16_validation["max_abs_representation_error"]
        > float(settings.get("fp16_max_abs_error", 0.001))
        or fp16_validation["decoding_agreement_fraction"] < 1.0
        or abs(fp16_validation["short_training_micro_per_difference"])
        > float(settings.get("fp16_training_per_tolerance", 0.1))
      ):
        raise ValueError("FP16 cache validation did not meet configured tolerances")
      fp16_validation["artifact_sha256"] = file_sha256(validation_path)
    codec = {
      "identity": {
        "dataset_fingerprint": prepared["dataset_fingerprint"],
        "backbone": "synthetic-phase3b-v1" if self.synthetic else "pinned-phoneticxeus",
        "checkpoint_sha256": estimate["checkpoint_sha256"],
        "device": self.device,
        "representations": list(estimate["dimensions"]),
        "target_settings": self.config.get("targets", {}),
        "fp16_validation": fp16_validation,
        "original_heads": ["4", "8", "12", "final"],
      },
      "dtype": dtype,
      "dimensions": estimate["dimensions"],
      "vocabulary": estimate["vocabulary"],
      "blank_id": estimate["blank_id"],
      "pretrained_head_sha256": None,
    }
    counts = estimate["frame_counts"]
    limit = int(settings.get("baseline_validation_examples", 12))
    if limit < 0:
      raise ValueError("baseline_validation_examples must be nonnegative")
    sample = (
      _representative_records(records, counts, limit, self.seed)
      if not self.synthetic
      else []
    )
    previous_path = self.root / "extract.json"
    previous = (
      _json(previous_path)
      if getattr(self.args, "resume", False) and previous_path.is_file()
      else {}
    )
    fallback = None
    if (
      self.storage_mode == "auto"
      and previous.get("storage") == "stream"
      and previous.get("codec", {}).get("identity") == codec["identity"]
    ):
      storage = "stream"
      fallback = previous.get("storage_fallback_reason")
    cache = self._disk_cache(codec) if storage == "disk" else None
    extracted = resumed = 0
    maximum_error = 0.0
    if cache is not None:
      for record in records:
        key = record["utt_id"]
        if cache.has_valid(key):
          resumed += 1
          continue
        try:
          item = self._extract_item(record, codec, schema)
          if int(item["valid_mask"].sum()) != counts[key]:
            raise RuntimeError(f"Verified frame count changed for {key}")
          cache.write(
            key,
            item["representations"],
            item["valid_mask"],
            item["timestamps"],
            item["metadata"],
            **item["targets"],
          )
        except (RepresentationStorageLimit, OSError) as exc:
          is_limit = isinstance(exc, RepresentationStorageLimit) or (
            exc.errno in {errno.ENOSPC, errno.EDQUOT}
          )
          if not is_limit or self.storage_mode != "auto" or dtype != "float32":
            raise
          fallback = str(exc)
          storage = "stream"
          break
        if dtype == "float16":
          maximum_error = max(
            maximum_error,
            max(
              float(np.max(np.abs(values - values.astype(np.float16)), initial=0))
              for values in item["representations"].values()
            ),
          )
        extracted += 1
    reader = (
      cache
      if storage == "disk"
      else StreamingRepresentations(
        records,
        lambda row: self._extract_item(row, codec, schema),
        identity=codec["identity"],
        frame_counts=counts,
      )
    )
    validation_ids = [row["utt_id"] for row in sample]
    reuse_validation = (
      extracted == 0
      and previous.get("storage") == storage
      and previous.get("codec", {}).get("identity") == codec["identity"]
      and previous.get("baseline_validation_ids") == validation_ids
    )
    first_item = None
    for row in [] if reuse_validation else sample:
      samples = _audio(row)
      item = (
        reader.read(row["utt_id"])
        if storage == "disk"
        else self._extract_item(row, codec, schema, samples=samples)
      )
      if int(item["valid_mask"].sum()) != counts[row["utt_id"]]:
        raise RuntimeError(f"Verified frame count changed for {row['utt_id']}")
      recognizer = self._frozen_recognizer()
      self.backbone_forwards["baseline_validation"] += 1
      baseline = recognizer.transcribe(samples)
      decoded = greedy_decode(
        item["targets"]["original_final_logits"],
        tuple(codec["vocabulary"]),
        codec["blank_id"],
        valid_mask=item["valid_mask"],
      )
      if (decoded.raw_phones, decoded.processed_ipa) != (
        baseline.raw_phones,
        baseline.processed_ipa,
      ):
        raise RuntimeError(f"Representation extraction changed B0 for {row['utt_id']}")
      if first_item is None:
        first_item = item
    if need_head:
      head_path = self.root / "pretrained_ctc_head.pt"
      prior_hash = previous.get("codec", {}).get("pretrained_head_sha256")
      if (
        reuse_validation
        and head_path.is_file()
        and file_sha256(head_path) == prior_hash
      ):
        codec["pretrained_head_sha256"] = prior_hash
      else:
        if first_item is None:
          record = next((row for row in records if counts[row["utt_id"]] > 0), None)
          if record is None:
            raise ValueError(
              "Need valid final states to export the pretrained CTC head"
            )
          first_item = reader.read(record["utt_id"])
        codec["pretrained_head_sha256"] = self._export_pretrained_head(
          codec, first_item
        )
    cache_dir = self.root / "representations"
    measured = sum(
      path.stat().st_size for path in cache_dir.rglob("*") if path.is_file()
    )
    if storage == "disk":
      self._recognizer = None
    return {
      "codec": codec,
      "storage": storage,
      "storage_fallback_reason": fallback,
      "examples": len(records),
      "extracted": extracted,
      "resumed": resumed,
      "measured_cache_bytes": measured,
      "measured_compressed_shard_bytes": sum(
        path.stat().st_size for path in cache_dir.rglob("*.npz")
      ),
      "disk": self._available_disk(),
      "fp16_max_abs_error": maximum_error if dtype == "float16" else None,
      "baseline_equivalence_checked": len(sample),
      "baseline_validation_ids": validation_ids,
      "baseline_validation_reused": reuse_validation,
    }

  def _a7(self, name):
    if name is None or self.selected[name].residual_base != "A7":
      return None
    item = self.references.get("A7")
    if item is None:
      raise ValueError(f"{name} requires exact saved Phase 3A A7 settings")
    experiment, _gate = item
    if (
      experiment.adaptive is not None
      or experiment.decoder != "greedy"
      or len(experiment.heads) < 2
    ):
      raise ValueError(
        "A7 residual adaptation requires the saved static fused-frame decoder"
      )
    return experiment

  def _dataset(self, partition, *, include_spans=False, teacher=None, experiment=None):
    codec = self._codec()
    records = [
      row for row in self._extraction_records() if row["partition"] == partition
    ]
    if partition == "training" and not include_spans:
      records = [row for row in records if row["cohort"] == "full_utterance"]
    residual = (
      teacher_for(
        {"source": "A7"}, codec["vocabulary"], codec["blank_id"], self.references
      )
      if self._a7(experiment) is not None
      else None
    )
    return CachedSequenceDataset(
      records, self._cache(), codec["vocabulary"], codec["blank_id"], teacher, residual
    )

  def _model(self, name):
    spec = self.selected[name]
    codec = self._codec()
    schema = ArticulatorySchema.from_dict(
      _json(self.root / "prepare.json")["articulatory_schema"]
    )
    architecture = self.config["architecture"]
    default_projection = int(
      self.mode_settings.get("projection_dim", architecture.get("projection_dim", 256))
    )

    def build(candidate, width):
      return self.model_class(
        {key: codec["dimensions"][key] for key in candidate.representations},
        width,
        len(codec["vocabulary"]),
        fusion_method=candidate.fusion_method,
        dropout=float(architecture.get("dropout", 0.1)),
        articulatory_schema=schema if candidate.articulatory else None,
        boundary=candidate.boundary,
        temporal_kernel_size=architecture.get("temporal_kernel_size"),
        head_strategy=candidate.head_strategy,
        residual_scale=float(architecture.get("residual_scale", 1.0)),
      )

    projection = int(spec.projection_dim or default_projection)
    if spec.parameter_match_to:
      target_spec = EXPERIMENTS[spec.parameter_match_to]
      target_count = build(target_spec, default_projection).trainable_parameters
      low, high = 1, 2048
      while low < high:
        middle = (low + high) // 2
        if build(spec, middle).trainable_parameters < target_count:
          low = middle + 1
        else:
          high = middle
      candidates = {max(1, low - 1), low}
      projection = min(
        candidates,
        key=lambda width: abs(build(spec, width).trainable_parameters - target_count),
      )
    return build(spec, projection)

  def _optimization_settings(self, spec):
    tuning = self.config.get("optimization", {})
    return {
      **self.config["training"],
      **self.mode_settings,
      **self.config.get("selection", {}),
      **tuning.get("strategies", {}).get(spec.head_strategy, {}),
      **tuning.get("experiments", {}).get(spec.experiment_id, {}),
      "seed": self.seed,
      "code_sha256": self.code_sha256,
      "require_known_span": spec.known_span_training,
      "diagnostic": self.diagnostic,
    }

  def readiness(self):
    prepared = _json(self.root / "prepare.json")
    counts = prepared["training_frame_counts"]
    records = [row for row in self._records() if row["partition"] == "training"]
    full = [row for row in records if row["cohort"] == "full_utterance"]
    limits = self.mode_settings.get("readiness", {})
    checks = {}
    for name, spec in self.selected.items():
      if not spec.trainable:
        continue
      settings = self._optimization_settings(spec)
      admitted = records if spec.known_span_training else full
      lengths = [counts[row["utt_id"]] for row in admitted]
      failures = []
      if spec.residual_base == "A7":
        try:
          self._a7(name)
        except ValueError as exc:
          failures.append(str(exc))
      minimum_examples = int(limits.get("minimum_full_examples", 1))
      minimum_clusters = int(limits.get("minimum_recording_clusters", 1))
      minimum_updates = max(
        int(limits.get("minimum_optimizer_updates", 1)),
        int(settings.get("min_optimizer_updates", 0)),
      )
      clusters = len({row["recording_cluster"] for row in full})
      if len(full) < minimum_examples:
        failures.append(f"full utterances {len(full)} < {minimum_examples}")
      if clusters < minimum_clusters:
        failures.append(
          f"full-utterance recording clusters {clusters} < {minimum_clusters}"
        )
      if spec.known_span_training and len(admitted) == len(full):
        failures.append("no admitted known spans for the span-training configuration")
      batches, steps = [], 0
      cohort_draws = {}
      if full and not (spec.known_span_training and len(admitted) == len(full)):
        sampler, batches, steps = training_plan(admitted, lengths, settings)
        cohort_draws = dict(
          Counter(
            admitted[i]["cohort"] for batch in sampler.batches_for(0) for i in batch
          )
        )
      if steps < minimum_updates:
        failures.append(f"planned optimizer updates {steps} < {minimum_updates}")
      checks[name] = {
        "ready": not failures,
        "reasons": failures,
        "training": cohort_summary(admitted),
        "batches_per_epoch": batches,
        "planned_optimizer_updates": steps,
        "learning_rate": settings.get("learning_rate", 0.001),
        "minimum_optimizer_updates": minimum_updates,
        "first_epoch_draws_by_cohort": cohort_draws,
        "oversized_singleton_examples": sum(
          length > settings["frame_budget"] for length in lengths
        ),
      }
    return {
      "ready": all(item["ready"] for item in checks.values()),
      "experiments": checks,
      "training_admission": prepared["training_admission"],
      "training_supervision_audit": prepared["training_supervision_audit"],
      "engineering_check_only": True,
    }

  def train(self):
    readiness = self.readiness()
    if not readiness["ready"]:
      failed = {
        name: item["reasons"]
        for name, item in readiness["experiments"].items()
        if not item["ready"]
      }
      raise ValueError(
        f"Training readiness failed: {failed}. Review prepare.json and readiness.json. "
        "Adjust the eligible quotas, epoch budget, or batch settings before training. "
        "Use smoke mode for execution-only checks."
      )
    codec = self._codec()
    partition = "training" if self.diagnostic else "selection"
    validation = self._dataset(partition)
    baseline = (
      None
      if self.diagnostic
      else _baseline_evaluation(
        validation.records, validation.cache, codec["vocabulary"], codec["blank_id"]
      )
    )
    results = {}
    for name, spec in self.selected.items():
      if not spec.trainable:
        results[name] = {"status": "reference_only", "trainable_parameters": 0}
        continue
      seed_everything(self.seed)
      model = self._model(name)
      if self.use_pinned_head_initialization(spec):
        path = self.root / "pretrained_ctc_head.pt"
        if file_sha256(path) != codec["pretrained_head_sha256"]:
          raise ValueError("Pretrained CTC projection checksum mismatch")
        artifact = torch.load(path, weights_only=True)
        if (artifact["vocabulary"], artifact["blank_id"]) != (
          codec["vocabulary"],
          codec["blank_id"],
        ):
          raise ValueError("Pretrained CTC projection vocabulary or blank mismatch")
        model.initialize_pretrained_head(artifact["weight"], artifact["bias"])
      run_settings = {
        **self._optimization_settings(spec),
        "posterior_weight": 0.0,
        "pretrained_head_sha256": codec.get("pretrained_head_sha256"),
        "expected_optimizer_updates": readiness["experiments"][name][
          "planned_optimizer_updates"
        ],
      }
      if _json(self.root / "extract.json")["storage"] == "stream":
        run_settings["workers"] = 0
      teacher = None
      if spec.posterior_regularization:
        options = self.config.get("posterior_regularization", {})
        teacher = teacher_for(
          options, codec["vocabulary"], codec["blank_id"], self.references
        )
        run_settings.update(
          posterior_weight=float(options.get("weight", 0.1)),
          posterior_temperature=float(options.get("temperature", 2.0)),
          teacher_source=options.get("source", "final"),
          teacher_artifacts=self.reference_paths,
        )
        if run_settings["posterior_weight"] <= 0:
          raise ValueError("Posterior ablation requires a positive KL weight")
      train = self._dataset(
        "training",
        include_spans=spec.known_span_training,
        teacher=teacher,
        experiment=name,
      )
      a7 = self._a7(name)
      validation_for_model = self._dataset(partition, experiment=name)
      if a7:
        run_settings["residual_base"] = asdict(a7)
        run_settings["residual_base_artifacts"] = self.reference_paths
      if spec.known_span_training and not any(
        row["cohort"] == "known_span" for row in train.records
      ):
        raise ValueError("Known-span ablation requires admitted training spans")
      equivalence_checked = self.verify_initial_head(
        spec,
        model,
        validation_for_model,
        tuple(codec["vocabulary"]),
        codec["blank_id"],
        a7,
      )
      if spec.posterior_regularization and run_settings["teacher_source"] == "external":
        directory = Path(os.path.expandvars(options["directory"])).expanduser()
        run_settings["teacher_files_sha256"] = sha256_json(
          [
            file_sha256(directory / f"{sha256_json(row['utt_id'])}.npz")
            for row in train.records
          ]
        )
      results[name] = train_model(
        model,
        train,
        validation_for_model,
        codec["vocabulary"],
        codec["blank_id"],
        self.root / name,
        run_settings,
        device=self.device,
        resume=self.args.resume,
        validation_baseline=baseline,
      )
      results[name]["experiment"] = spec.to_dict()
      results[name]["initial_pretrained_equivalence_checked"] = equivalence_checked
      if teacher is not None:
        results[name]["posterior_regularization"] = {
          "source": run_settings["teacher_source"],
          "weight": run_settings["posterior_weight"],
          "temperature": run_settings["posterior_temperature"],
        }
    metrics = []
    for name, value in results.items():
      rows = (
        [value["initial_validation"], *value["history"]]
        if "initial_validation" in value
        else []
      )
      for row in rows:
        metrics.append(json.dumps({"experiment": name, **row}, sort_keys=True))
    atomic_write_text(
      self.root / "training_metrics.jsonl",
      "\n".join(metrics) + ("\n" if metrics else ""),
    )
    return {
      "experiments": results,
      "shared_cache": True,
      "scoring_partition": "training_fit_only" if self.diagnostic else "selection",
    }

  def use_pinned_head_initialization(self, spec):
    return spec.head_strategy == "pretrained"

  def verify_initial_head(self, spec, model, dataset, vocabulary, blank_id, a7):
    return spec.head_strategy != "replacement" and _verify_initial_head(
      model, dataset, vocabulary, blank_id, a7
    )

  def select(self):
    training = _json(self.root / "train.json")["experiments"]
    selected = {}
    for name, value in training.items():
      selected[name] = (
        {"status": value["status"]}
        if value["status"] != "trained"
        else {
          "checkpoint": value["checkpoint"],
          "best_epoch": value["best_epoch"],
          "validation_micro_per": value["best_validation_micro_per"],
          "selection_metric": "validation micro PER",
          "tie_break": "earliest epoch",
          "status": "trained",
          "metrics": value["initial_validation"]
          if value["best_epoch"] == 0
          else value["history"][value["best_epoch"] - 1],
        }
      )
    eligible = [
      (name, row) for name, row in selected.items() if row["status"] == "trained"
    ]
    winner = (
      min(eligible, key=lambda pair: (pair[1]["validation_micro_per"], pair[0]))[0]
      if eligible
      else None
    )
    return {"partition": "selection", "experiments": selected, "architecture": winner}

  def _trained(self):
    return [
      name
      for name, row in _json(self.root / "select.json")["experiments"].items()
      if row["status"] == "trained"
    ]

  def _load_model(self, name):
    model = self._model(name)
    selected = _json(self.root / "select.json")["experiments"][name]
    load_checkpoint(selected["checkpoint"], model, device=self.device)
    return model

  def calibrate(self):
    codec = self._codec()
    results = {}
    for name in self._trained():
      dataset = self._dataset("calibration", experiment=name)
      model = self._load_model(name)
      settings = self.config.get("calibration", {})
      trials = []
      for blank_bias in settings.get("blank_biases", (0.0,)):
        for temperature in settings.get("temperatures", (1.0,)):
          evaluation = evaluate_model(
            model,
            dataset,
            codec["vocabulary"],
            codec["blank_id"],
            device=self.device,
            blank_bias=float(blank_bias),
            temperature=float(temperature),
          )
          trials.append(
            {
              "decoder": "greedy",
              "blank_bias": float(blank_bias),
              "temperature": float(temperature),
              "micro_per": evaluation["summary"]["micro"]["per"],
            }
          )
      best_greedy = min(
        trials,
        key=lambda row: (
          row["micro_per"],
          abs(row["blank_bias"]),
          abs(row["temperature"] - 1),
        ),
      )
      beam_width = int(settings.get("beam_width", 0))
      if beam_width:
        beam = evaluate_model(
          model,
          dataset,
          codec["vocabulary"],
          codec["blank_id"],
          device=self.device,
          beam_width=beam_width,
          blank_bias=best_greedy["blank_bias"],
          temperature=best_greedy["temperature"],
        )
        trials.append(
          {
            "decoder": "beam",
            "beam_width": beam_width,
            "blank_bias": best_greedy["blank_bias"],
            "temperature": best_greedy["temperature"],
            "micro_per": beam["summary"]["micro"]["per"],
          }
        )
      winner = min(
        trials,
        key=lambda row: (
          row["micro_per"],
          row["decoder"] != "greedy",
          abs(row["blank_bias"]),
          abs(row["temperature"] - 1),
        ),
      )
      results[name] = {"selected": winner, "trials": trials}
    return {
      "partition": "calibration",
      "experiments": results,
      "note": (
        "Decoder gains are reported separately from representation-learning gains."
      ),
    }

  def evaluate(self):
    codec = self._codec()
    cache = self._cache()
    partition = "protected" if self.evaluate_protected else "development"
    records = [row for row in self._records() if row["partition"] == partition]
    if self.evaluate_protected and not records:
      raise ValueError("No protected records are available")
    baseline = _baseline_evaluation(
      records, cache, codec["vocabulary"], codec["blank_id"]
    )
    results = {"B0": baseline}
    calibrated = {}
    for name in self._trained():
      dataset = self._dataset(partition, experiment=name)
      model = self._load_model(name)
      results[name] = evaluate_model(
        model, dataset, codec["vocabulary"], codec["blank_id"], device=self.device
      )
      calibration = _json(self.root / "calibrate.json")["experiments"][name]
      selected_decoder = calibration["selected"]
      if (
        selected_decoder["decoder"] == "beam"
        or selected_decoder["blank_bias"] != 0
        or selected_decoder["temperature"] != 1
      ):
        calibrated[name] = evaluate_model(
          model,
          dataset,
          codec["vocabulary"],
          codec["blank_id"],
          device=self.device,
          beam_width=selected_decoder.get("beam_width"),
          blank_bias=selected_decoder["blank_bias"],
          temperature=selected_decoder["temperature"],
        )
    controls = {}
    for name in REFERENCE_IDS:
      if name not in self.references:
        controls[name] = {"status": "original_configuration_unavailable"}
        continue
      control = self.references[name]
      controls[name] = {
        **_baseline_evaluation(
          records, cache, codec["vocabulary"], codec["blank_id"], control
        ),
        "experiment": asdict(control[0]),
        "status": "scored",
      }
    repetitions = int(self.mode_settings.get("bootstrap_repetitions", 100))

    def per(rows):
      phones = sum(row["reference_phone_count"] for row in rows)
      return 100 * sum(row["errors"] for row in rows) / phones

    paired = {}
    language_analysis = {}
    ablation_comparisons = {}
    training = _json(self.root / "train.json")["experiments"]
    for name, value in results.items():
      if name == "B0":
        continue
      paired[name] = {
        "vs_B0": paired_bootstrap_difference(
          value["rows"],
          baseline["rows"],
          per,
          cluster_field="recording_cluster",
          repetitions=repetitions,
          seed=self.seed,
        )
      }
      if "B1" in results and name != "B1":
        paired[name]["vs_B1"] = paired_bootstrap_difference(
          value["rows"],
          results["B1"]["rows"],
          per,
          cluster_field="recording_cluster",
          repetitions=repetitions,
          seed=self.seed + 1,
        )
      for control_name, control_value in controls.items():
        if control_value["status"] != "scored" or control_name == "A0":
          continue
        paired[name][f"vs_{control_name}"] = paired_bootstrap_difference(
          value["rows"],
          control_value["rows"],
          per,
          cluster_field="recording_cluster",
          repetitions=repetitions,
          seed=self.seed,
        )
      language_analysis[name] = language_deltas(
        value, baseline, training[name]["admitted_training_examples_by_language"]
      )
      for suffix in ("-SPAN", "-KL"):
        if name.endswith(suffix) and (parent := name.removesuffix(suffix)) in results:
          ablation_comparisons[name] = {
            "control": parent,
            "by_cohort_delta_pp": {
              cohort: {
                metric: summary["micro"][metric]
                - results[parent]["per_cohort"][cohort]["micro"][metric]
                for metric in ("per", "deletion_rate", "insertion_rate")
              }
              for cohort, summary in value["per_cohort"].items()
            },
          }
    return {
      "partition": partition,
      "protected_evaluation_explicitly_enabled": self.evaluate_protected,
      "primary_greedy_results": results,
      "decoder_calibrated_results": calibrated,
      "reference_controls": controls,
      "phase3a_artifacts": self.reference_paths,
      "language_analysis_vs_B0": language_analysis,
      "ablation_comparisons": ablation_comparisons,
      "held_out_languages": _json(self.root / "prepare.json")["held_out_languages"],
      "paired_differences": paired,
      "independent_clusters": len({row["recording_cluster"] for row in records}),
      "pretrained_exposure": (
        "unknown; the historical frozen benchmark informed Phase 2 diagnostics"
      ),
    }

  def robustness(self):
    settings = self.config.get("robustness", {})
    if not settings.get("enabled", False):
      return {
        "status": "disabled",
        "reason": (
          "Enable only on independent development audio; cached clean "
          "representations cannot emulate waveform perturbations."
        ),
        "conditions": settings.get("conditions", []),
        "infrastructure": (
          "src.robustness.perturbations is reused; no invariance is assumed "
          "for formant/rate transformations"
        ),
      }
    if self.synthetic:
      return {
        "status": "not_applicable_to_synthetic_features",
        "conditions": settings.get("conditions", []),
      }
    from src.robustness.perturbations import perturb

    codec = self._codec()
    records = [row for row in self._records() if row["partition"] == "development"][
      : int(settings.get("maximum_examples", 50))
    ]
    names = [
      name
      for name in settings.get("experiments", ("B5", "B7"))
      if name in self._trained()
    ]
    if not names:
      return {"status": "no_selected_robustness_experiments"}
    recognizer = self._frozen_recognizer()
    models = {name: self._load_model(name).to(self.device).eval() for name in names}

    def recognize(model, samples, a7):
      output = self._observe(
        recognizer,
        samples,
        purpose="robustness_representation",
        representations=tuple(model.input_dims),
        heads=a7.heads if a7 else ("final",),
      )
      mask = torch.ones((1, output.valid_frames), dtype=torch.bool, device=self.device)
      representations = {
        name: torch.from_numpy(values).unsqueeze(0).to(self.device)
        for name, values in output.representations.items()
      }
      timestamps = (
        torch.from_numpy(output.frame_timestamps_sec).unsqueeze(0).to(self.device)
      )
      with torch.inference_mode():
        base = (
          fused_frame_log_probabilities(
            output.logits, output.valid_mask, a7, output.blank_id
          )
          if a7
          else output.logits["final"]
        )
        logits = (
          model(
            representations,
            mask,
            timestamps={name: timestamps for name in representations},
            pretrained_logits=torch.from_numpy(base).unsqueeze(0).to(self.device),
          )["ipa_logits"][0]
          .cpu()
          .numpy()
        )
      return list(
        greedy_decode(logits, tuple(codec["vocabulary"]), codec["blank_id"]).tokens
      )

    results = {}
    policies = {}
    for model_name, model in models.items():
      a7 = self._a7(model_name)
      clean_rows = []
      condition_rows = {condition: [] for condition in settings["conditions"]}
      for record in records:
        samples = _audio(record)
        clean = recognize(model, samples, a7)
        clean_rows.append(token_metrics(record["reference"], clean, features=True))
        for condition in condition_rows:
          kind, raw = condition.split("=", 1)
          transformed = perturb(
            samples,
            16000,
            kind,
            float(raw),
            seed=int(sha256_json([self.seed, record["utt_id"], condition]), 16)
            % (2**32),
          )
          hypothesis = recognize(model, transformed.samples, a7)
          condition_rows[condition].append(
            token_metrics(record["reference"], hypothesis, features=True)
          )
          policies[condition] = {
            "reference_policy": transformed.reference_policy,
            "may_cross_phonetic_boundary": transformed.may_cross_phonetic_boundary,
            "method": transformed.method,
          }
      clean_summary = aggregate(clean_rows)
      clean_per = clean_summary["micro"]["per"]
      results[model_name] = {
        "clean": clean_summary,
        "conditions": {
          condition: {
            "metrics": aggregate(rows),
            "per_degradation": aggregate(rows)["micro"]["per"] - clean_per,
          }
          for condition, rows in condition_rows.items()
        },
      }
    return {
      "status": "completed",
      "examples": len(records),
      "results": results,
      "reference_policies": policies,
      "note": (
        "Phonetic-sensitivity transformations are reported, not treated as "
        "automatic invariance requirements."
      ),
    }

  def profile(self):
    evaluation = _json(self.root / "evaluate.json")["primary_greedy_results"]
    cache_bytes = _json(self.root / "extract.json")["measured_cache_bytes"]
    profiles = {
      "B0": {
        "trainable_parameters": 0,
        "cache_bytes": cache_bytes,
        "micro_per": evaluation["B0"]["summary"]["micro"]["per"],
      }
    }
    for name in self._trained():
      item = self._dataset("development", experiment=name)[0]
      batch = _to_device(collate_sequences([item], inference=True), self.device)
      model = self._load_model(name).to(self.device).eval()
      times = []
      with torch.inference_mode():
        for _ in range(int(self.mode_settings.get("profile_repetitions", 5))):
          start = perf_counter()
          forward_batch(model, batch)
          if self.device.startswith("cuda"):
            torch.cuda.synchronize()
          times.append(perf_counter() - start)
      checkpoint = Path(
        _json(self.root / "select.json")["experiments"][name]["checkpoint"]
      )
      profiles[name] = {
        "total_parameters": sum(value.numel() for value in model.parameters()),
        "trainable_parameters": model.trainable_parameters,
        "additional_checkpoint_bytes": checkpoint.stat().st_size,
        "cache_bytes": cache_bytes,
        "fusion_and_heads_latency_seconds": {
          "mean": float(np.mean(times)),
          "samples": times,
        },
        "micro_per": evaluation[name]["summary"]["micro"]["per"],
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated()
        if self.device.startswith("cuda")
        else None,
        "live_backbone_included": False,
      }
    live = {}
    if not self.synthetic:
      recognizer = self._frozen_recognizer()
      records = [row for row in self._records() if row["partition"] == "development"][
        : int(self.mode_settings.get("live_profile_examples", 10))
      ]
      for name in self._trained():
        a7 = self._a7(name)
        model = self._load_model(name).to(self.device).eval()
        extraction_times, head_times, decoding_times, total_times = [], [], [], []
        audio_seconds = 0.0
        if self.device.startswith("cuda"):
          torch.cuda.reset_peak_memory_stats()
        for record in records:
          samples = _audio(record)
          audio_seconds += len(samples) / 16000
          total_start = perf_counter()
          start = perf_counter()
          output = self._observe(
            recognizer,
            samples,
            purpose="profiling_representation",
            representations=tuple(model.input_dims),
            heads=a7.heads if a7 else ("final",),
          )
          if self.device.startswith("cuda"):
            torch.cuda.synchronize()
          extraction_times.append(perf_counter() - start)
          mask = torch.ones(
            (1, output.valid_frames), dtype=torch.bool, device=self.device
          )
          representations = {
            layer: torch.from_numpy(values).unsqueeze(0).to(self.device)
            for layer, values in output.representations.items()
          }
          timestamps = (
            torch.from_numpy(output.frame_timestamps_sec).unsqueeze(0).to(self.device)
          )
          start = perf_counter()
          with torch.inference_mode():
            base = (
              fused_frame_log_probabilities(
                output.logits, output.valid_mask, a7, output.blank_id
              )
              if a7
              else output.logits["final"]
            )
            logits = (
              model(
                representations,
                mask,
                timestamps={layer: timestamps for layer in representations},
                pretrained_logits=torch.from_numpy(base).unsqueeze(0).to(self.device),
              )["ipa_logits"][0]
              .cpu()
              .numpy()
            )
          if self.device.startswith("cuda"):
            torch.cuda.synchronize()
          head_times.append(perf_counter() - start)
          start = perf_counter()
          greedy_decode(
            logits,
            tuple(self._codec()["vocabulary"]),
            self._codec()["blank_id"],
          )
          decoding_times.append(perf_counter() - start)
          total_times.append(perf_counter() - total_start)
        live[name] = {
          "examples": len(records),
          "representation_extraction_seconds": extraction_times,
          "fusion_and_head_seconds": head_times,
          "decoding_seconds": decoding_times,
          "end_to_end_seconds": total_times,
          "real_time_factor": sum(total_times) / audio_seconds
          if audio_seconds
          else None,
          "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated()
          if self.device.startswith("cuda")
          else None,
          "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved()
          if self.device.startswith("cuda")
          else None,
        }
    return {
      "measurements": profiles,
      "live_audio_measurements": live,
      "warning": (
        "Cached fusion timing is distinct from live audio inference. "
        "Layer 12 does not reduce encoder computation."
      ),
    }

  def synthesis(self):
    evaluation = _json(self.root / "evaluate.json")
    profile = _json(self.root / "profile.json")
    robustness = _json(self.root / "robustness.json")
    plots = _plots(self.root, evaluation, profile, robustness)
    rows = []
    for name, value in evaluation["primary_greedy_results"].items():
      metric = value["summary"]["micro"]
      params = profile["measurements"].get(name, {}).get("trainable_parameters", 0)
      rows.append(
        (
          name,
          metric["per"],
          metric["pfer"],
          metric["deletion_rate"],
          metric["insertion_rate"],
          params,
        )
      )
    report = [
      "# Phase 3B representation fusion report",
      "",
      f"Mode `{self.mode}`, evaluation partition `{evaluation['partition']}`.",
      "",
      "| Experiment | Micro PER | Micro PFER | Deletion rate | Insertion rate | "
      "Trainable parameters |",
      "|---|---:|---:|---:|---:|---:|",
    ]
    report.extend(
      f"| {name} | {per:.2f}% | "
      f"{f'{pfer:.2f}%' if pfer is not None else 'unsupported'} | "
      f"{deletion:.2f}% | {insertion:.2f}% | {params:,} |"
      for name, per, pfer, deletion, insertion, params in rows
    )
    selection = _json(self.root / "select.json")["architecture"]
    if selection:
      report.extend(["", f"`{selection}` ranked first on the selection cohort."])
    comparisons = {
      **evaluation["primary_greedy_results"],
      **evaluation["reference_controls"],
    }
    report.extend(
      [
        "",
        "| Experiment | Full-utterance PER | Known-span PER |",
        "|---|---:|---:|",
      ]
    )
    for name, value in comparisons.items():
      cohorts = value.get("per_cohort", {})
      rates = [
        f"{cohorts[cohort]['micro']['per']:.2f}%" if cohort in cohorts else "—"
        for cohort in ("full_utterance", "known_span")
      ]
      report.append(f"| {name} | {' | '.join(rates)} |")
    missing = [
      name
      for name, value in evaluation["reference_controls"].items()
      if value["status"] != "scored"
    ]
    if missing:
      report.extend(
        ["", f"Original decoder artifacts needed for {', '.join(missing)}."]
      )
    report.extend(
      [
        "",
        "Results are empirical only for the named run and cohort. Auxiliary "
        "weights are provisional. The historical frozen benchmark informed "
        "Phase 2 diagnostics and pretrained exposure is unknown.",
      ]
    )
    atomic_write_text(self.root / "phase3b_report.md", "\n".join(report) + "\n")
    return {
      "experiments": [row[0] for row in rows],
      "plots": plots,
      "report": str((self.root / "phase3b_report.md").resolve()),
      "limitations": [
        "No real-data claim is made by synthetic smoke runs.",
        "Protected evaluation is disabled unless explicitly requested.",
        "Phase 3A selection must be loaded when available.",
      ],
    }

  def run(self):
    stages = self.stages
    allowed = tuple(stages)
    if self.diagnostic:
      allowed = allowed[: allowed.index("train") + 1]
    names = self.args.stage or list(allowed)
    if set(names) - set(allowed):
      raise ValueError("Diagnostic runs end at training-set metrics")
    if len(names) != len(set(names)) or set(names) - stages.keys():
      raise ValueError("Unknown or duplicate Phase 3B stage")
    if self.args.dry_run:
      return {
        "dry_run": True,
        "output": str(self.root),
        "stages": names,
        "experiments": list(self.selected),
        "synthetic": self.synthetic,
        "storage": self.storage_mode,
      }
    self.root.mkdir(parents=True, exist_ok=True)
    state_path = self.root / "workflow_state.json"
    progress = self.root / "progress.jsonl"
    with exclusive_lock(self.root / ".workflow.lock"):
      state = _json(state_path) if state_path.is_file() else {}
      statuses = {}

      def fingerprint(name):
        return sha256_json(
          {
            "stage": name,
            "config": file_sha256(self.config_path),
            "code": self.code_sha256,
            "mode": self.mode,
            "synthetic": self.synthetic,
            "device": self.device,
            "external": self.external_identity,
            "phase3a_artifacts": self.reference_paths,
            "external_teacher_sha256": self.external_teacher_identity,
            "evaluate_protected": self.evaluate_protected,
            "storage": self.storage_mode,
            "experiments": list(self.selected),
            "dependencies": {
              dep: state.get(dep, {}).get("sha256") for dep in stages[name]
            },
          }
        )

      def valid(name):
        path = self.root / f"{name}.json"
        item = state.get(name, {})
        return (
          path.is_file()
          and item.get("fingerprint") == fingerprint(name)
          and item.get("sha256") == file_sha256(path)
          and all(valid(dep) for dep in stages[name])
          and (
            name != "select"
            or (
              (self.root / "selection.json").is_file()
              and file_sha256(self.root / "selection.json") == file_sha256(path)
            )
          )
          and (
            name != "calibrate"
            or (
              (self.root / "calibration.json").is_file()
              and file_sha256(self.root / "calibration.json") == file_sha256(path)
            )
          )
          and (name != "synthesis" or (self.root / self.report_filename).is_file())
        )

      for name in names:
        if not all(valid(dep) for dep in stages[name]):
          raise ValueError(f"{name} has missing or stale dependencies")
        if name == "extract" and "train" in names and valid("readiness"):
          report = _json(self.root / "readiness.json")
          if not report["ready"]:
            failures = {
              key: value["reasons"]
              for key, value in report["experiments"].items()
              if not value["ready"]
            }
            raise ValueError(
              f"Training readiness failed: {failures}. Review readiness.json."
            )
        if self.args.resume and valid(name) and name not in self.refresh_stages:
          statuses[name] = "resumed"
          _progress(progress, name, "resumed")
          continue
        _progress(progress, name, "started")
        started = perf_counter()
        before = self.backbone_forwards.copy()
        try:
          result = getattr(self, name)()
          counts = dict(self.backbone_forwards - before)
          result["backbone_forward_counts"] = counts
          result["forward_calls_this_invocation"] = sum(counts.values())
          path = self.root / f"{name}.json"
          atomic_write_json(path, result)
          if name == "select":
            atomic_write_json(self.root / "selection.json", result)
          elif name == "calibrate":
            atomic_write_json(self.root / "calibration.json", result)
          state[name] = {"fingerprint": fingerprint(name), "sha256": file_sha256(path)}
          atomic_write_json(state_path, state)
          statuses[name] = "completed"
          _progress(
            progress,
            name,
            "completed",
            seconds=perf_counter() - started,
            backbone_forward_counts=counts,
          )
        except BaseException as exc:
          _progress(
            progress,
            name,
            "failed",
            error=f"{type(exc).__name__}: {exc}",
            backbone_forward_counts=dict(self.backbone_forwards - before),
          )
          raise
    return {"output": str(self.root), "stages": statuses, "synthetic": self.synthetic}


def _plots(root, evaluation, profile, robustness):
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  plot_root = root / "plots"
  plot_root.mkdir(parents=True, exist_ok=True)
  results = evaluation["primary_greedy_results"]
  names = list(results)
  metrics = {
    "error_types": (
      [results[name]["summary"]["micro"][key] for name in names]
      for key in ("substitution_rate", "deletion_rate", "insertion_rate")
    ),
    "accuracy_compute": None,
  }
  paths = []
  values = list(metrics["error_types"])
  figure, axis = plt.subplots(figsize=(7, 4))
  x = np.arange(len(names))
  for offset, (label, row) in enumerate(
    zip(("substitution", "deletion", "insertion"), values, strict=True)
  ):
    axis.bar(x + (offset - 1) * 0.25, row, 0.25, label=label)
  axis.set_xticks(x, names)
  axis.set_ylabel("Rate (%)")
  axis.legend()
  figure.tight_layout()
  path = plot_root / "error_type_comparison.png"
  figure.savefig(path)
  plt.close(figure)
  paths.append(str(path.resolve()))

  figure, axis = plt.subplots(figsize=(6, 4))
  for name in names:
    measurement = profile["measurements"].get(name, {})
    axis.scatter(
      measurement.get("trainable_parameters", 0),
      results[name]["summary"]["micro"]["per"],
      label=name,
    )
  axis.set_xlabel("Trainable parameters")
  axis.set_ylabel("Micro PER (%)")
  axis.legend(ncol=2)
  figure.tight_layout()
  path = plot_root / "accuracy_compute.png"
  figure.savefig(path)
  plt.close(figure)
  paths.append(str(path.resolve()))

  history = [
    json.loads(line)
    for line in (root / "training_metrics.jsonl").read_text().splitlines()
    if line
  ]
  for filename, field, ylabel in (
    ("training_validation_loss.png", "total", "Training loss"),
    ("validation_per.png", "validation_micro_per", "Validation micro PER (%)"),
  ):
    figure, axis = plt.subplots(figsize=(7, 4))
    for name in sorted({row["experiment"] for row in history}):
      rows = [
        row
        for row in history
        if row["experiment"] == name and (field != "total" or "training" in row)
      ]
      values = (
        [row["training"][field] for row in rows]
        if field == "total"
        else [row[field] for row in rows]
      )
      axis.plot([row["epoch"] for row in rows], values, marker="o", label=name)
    axis.set_xlabel("Epoch")
    axis.set_ylabel(ylabel)
    axis.legend(ncol=2)
    figure.tight_layout()
    path = plot_root / filename
    figure.savefig(path)
    plt.close(figure)
    paths.append(str(path.resolve()))

  articulatory = {
    f"{name}:{property_name}": metrics["macro_f1"]
    for name, value in results.items()
    for property_name, metrics in value.get("articulatory", {}).items()
    if metrics["macro_f1"] is not None
  }
  figure, axis = plt.subplots(figsize=(9, 4))
  if articulatory:
    axis.bar(range(len(articulatory)), articulatory.values())
    axis.set_xticks(range(len(articulatory)), articulatory.keys(), rotation=75)
    axis.set_ylabel("Macro F1")
  else:
    axis.text(0.5, 0.5, "No articulatory results", ha="center", va="center")
    axis.set_axis_off()
  figure.tight_layout()
  path = plot_root / "articulatory_performance.png"
  figure.savefig(path)
  plt.close(figure)
  paths.append(str(path.resolve()))

  boundary = {
    name: value["boundary"]
    for name, value in results.items()
    if value.get("boundary") is not None
  }
  figure, axis = plt.subplots(figsize=(6, 4))
  if boundary:
    labels = list(boundary)
    x = np.arange(len(labels))
    for offset, metric in enumerate(("precision", "recall", "f1")):
      axis.bar(
        x + (offset - 1) * 0.25,
        [boundary[name][metric] for name in labels],
        0.25,
        label=metric,
      )
    axis.set_xticks(x, labels)
    axis.legend()
  else:
    axis.text(0.5, 0.5, "No boundary results", ha="center", va="center")
    axis.set_axis_off()
  figure.tight_layout()
  path = plot_root / "boundary_performance.png"
  figure.savefig(path)
  plt.close(figure)
  paths.append(str(path.resolve()))

  figure, axis = plt.subplots(figsize=(8, 4))
  if robustness.get("status") == "completed":
    for name, value in robustness["results"].items():
      conditions = list(value["conditions"])
      axis.plot(
        conditions,
        [value["conditions"][key]["per_degradation"] for key in conditions],
        marker="o",
        label=name,
      )
    axis.tick_params(axis="x", rotation=60)
    axis.set_ylabel("PER degradation (percentage points)")
    axis.legend()
  else:
    axis.text(
      0.5,
      0.5,
      f"Robustness {robustness.get('status', 'unavailable')}",
      ha="center",
      va="center",
    )
    axis.set_axis_off()
  figure.tight_layout()
  path = plot_root / "robustness_degradation.png"
  figure.savefig(path)
  plt.close(figure)
  paths.append(str(path.resolve()))
  return paths


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", default="configs/phase3b/workflow.toml")
  parser.add_argument(
    "--mode",
    choices=("smoke", "diagnostic", "pilot", "intermediate", "full"),
    default="smoke",
  )
  parser.add_argument("--recipe")
  parser.add_argument("--output")
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--storage", choices=("auto", "disk", "stream"))
  parser.add_argument("--phase3a-artifact-dir")
  parser.add_argument("--synthetic", action="store_true")
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("--resume", action="store_true")
  parser.add_argument("--evaluate-protected", action="store_true")
  parser.add_argument("--stage", action="append", choices=tuple(STAGES))
  parser.add_argument("--experiment", action="append")
  args = parser.parse_args()
  print(json.dumps(Workflow(args).run(), indent=2))


if __name__ == "__main__":
  main()
