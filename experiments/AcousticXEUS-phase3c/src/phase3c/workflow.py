"""Phase 3C cohort reuse, acoustic caching, and matched training."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from src.artifacts import atomic_write_json, atomic_write_text, sha256_json
from src.config import file_sha256, load_toml
from src.diagnostics.acoustic_features import implementation_fingerprint
from src.phase3.extraction import _audio
from src.phase3b.cache import RepresentationCache, StreamingRepresentations
from src.phase3b.data import CachedSequenceDataset, collate_sequences, forward_batch
from src.phase3b.eligibility import admit_training, evaluation_sample
from src.phase3b.evaluation import recognition_summary
from src.phase3b.experiments import select_experiments
from src.phase3b.workflow import STAGES, _json
from src.phase3b.workflow import Workflow as Phase3BWorkflow
from src.robustness.perturbations import perturb

from .acoustic import Config, extract, feature_groups
from .alignment import align
from .cache import AcousticCache
from .evaluation import paired, phone_analysis, score_tokens, summarize
from .experiments import select
from .model import ConditionedModel
from .normalization import fit, transform


def _overlay(base, changes):
  result = dict(base)
  for key, value in changes.items():
    if isinstance(value, dict) and isinstance(result.get(key), dict):
      result[key] = _overlay(result[key], value)
    else:
      result[key] = value
  return result


def _cohort_identity(row):
  return {
    key: row.get(key)
    for key in (
      "audio_sha256",
      "native_crop",
      "source_sample_rate",
      "duration_sec",
      "reference",
      "intervals",
      "recording_cluster",
      "partition",
      "cohort",
    )
  }


def _offset(row):
  return row.get("native_crop", (0, 0))[0] / row["source_sample_rate"]


class AcousticDataset(CachedSequenceDataset):
  def __init__(
    self, source, reader, spec, stats, seed, *, features=False, residual=None
  ):
    super().__init__(
      source.records,
      source.cache,
      source.vocabulary,
      source.blank_id,
      source.teacher,
      residual if residual is not None else source.residual,
    )
    self.reader, self.spec, self.stats, self.seed = reader, spec, stats, seed
    self.score_tokens = score_tokens if features else None

  def __getitem__(self, index):
    item = super().__getitem__(index)
    if not self.spec["groups"]:
      return item
    record = item["record"]
    aligned = item.pop("augmented_acoustics", None)
    if aligned is None:
      _, aligned = self.reader(record)
    if not np.allclose(
      aligned.times, item["timestamps"] + _offset(record), rtol=0, atol=1e-8
    ) or not np.array_equal(aligned.frame_valid, item["valid_mask"]):
      raise ValueError("Acoustic cache and verified neural frame geometry disagree")
    values = transform(
      aligned,
      self.spec["normalization"],
      self.stats,
      speaker=record.get("speaker_id") if record.get("speaker_reliable") else None,
    )
    valid, reliability = aligned.valid, aligned.reliability
    if self.spec["shuffle"]:
      indices = np.flatnonzero(aligned.frame_valid)
      rng = np.random.default_rng(
        int(sha256_json([self.seed, item["utt_id"]])[:16], 16)
      )
      order = np.arange(len(values))
      order[indices] = rng.permutation(indices)
      values, valid, reliability = values[order], valid[order], reliability[order]
    item["targets"].update(
      acoustic_values=values, acoustic_valid=valid, acoustic_reliability=reliability
    )
    return item


class Workflow(Phase3BWorkflow):
  model_class = ConditionedModel
  report_filename = "phase3c_report.md"
  refresh_stages = {"extract", "acoustic"}
  stages = {
    **dict(list(STAGES.items())[: list(STAGES).index("train")]),
    "acoustic": ("estimate",),
    "normalize": ("acoustic",),
    "train": ("extract", "normalize", "readiness"),
    **dict(list(STAGES.items())[list(STAGES).index("select") :]),
  }

  @staticmethod
  def load_workflow_config(path):
    config = load_toml(path)
    inherited = path.parent / config["base_workflow"]
    return _overlay(load_toml(inherited), config)

  def __init__(self, args):
    requested = args.experiment
    args.experiment = None
    try:
      super().__init__(args)
    finally:
      args.experiment = requested
    self.diagnostic = self.mode == "diagnostic"
    settings = self.config.get("phase3c", {})
    self.reference = args.reference or settings.get("reference", "B3")
    base = select_experiments([self.reference], self.config.get("ablations"))[
      self.reference
    ]
    if not base.trainable:
      raise ValueError(
        "A Phase 3C reference requires trainable Phase 3B prediction heads"
      )
    self.cohort_run = Path(args.cohort_run).resolve() if args.cohort_run else None
    self.neural_run = Path(args.neural_run).resolve() if args.neural_run else None
    self.continuation = (
      Path(args.initialize_from).resolve() if args.initialize_from else None
    )
    self.freeze_head = args.freeze_head
    if self.freeze_head and not self.continuation:
      raise ValueError("Freezing the prediction head requires a Phase 3B checkpoint")
    if not self.synthetic and self.cohort_run is None and not args.dry_run:
      raise ValueError("Use --cohort-run with a verified Phase 3B prepare.json")
    for path in (self.cohort_run, self.neural_run):
      if path is not None and (
        path == self.root or path in self.root.parents or self.root in path.parents
      ):
        raise ValueError("Phase 3C output must be separate from its Phase 3B inputs")
    names = requested or (
      ["C0", "C1"] if self.diagnostic else settings.get("experiments", ["C0", "C5"])
    )
    self.augmentation_base = settings.get("augmentation_base", "C7")
    self.matrix = select(
      names,
      self.config.get("experiments", {}),
      continuation=bool(self.continuation),
      augmentation_base=self.augmentation_base,
    )
    if self.continuation and "C0" not in names:
      raise ValueError("Include C0 as the matched continuation-training control")
    self.selected = {
      name: replace(
        base,
        experiment_id=name,
        articulatory=settings.get("articulatory", base.articulatory),
        boundary=settings.get("boundary", base.boundary),
      )
      for name in names
    }
    self.acoustic_config = Config(**self.config.get("acoustic", {}))
    self.groups = feature_groups(self.acoustic_config)
    self.alignment = settings.get("alignment", "linear")
    self.encoder = self.config.get("encoder", {})
    self.cache_root = (
      Path(args.acoustic_cache_dir).resolve()
      if args.acoustic_cache_dir
      else self.root / "acoustics"
    )
    if any(
      path is not None and (path == self.cache_root or path in self.cache_root.parents)
      for path in (self.cohort_run, self.neural_run)
    ):
      raise ValueError("Acoustic cache must be separate from Phase 3B inputs")
    source_files = sorted(Path(__file__).parent.glob("*.py"))
    source_files.append(self.config_path.parent / self.config["base_workflow"])
    self.code_sha256 = sha256_json(
      [
        self.code_sha256,
        implementation_fingerprint(),
        [(path.name, file_sha256(path)) for path in source_files],
      ]
    )
    self.acoustic_identity = {
      "extraction": asdict(self.acoustic_config),
      "implementation": self.code_sha256,
      "alignment": self.alignment,
    }
    self.external_identity.extend(
      [
        [
          "phase3c",
          self.reference,
          self.matrix,
          str(self.cache_root),
          self.freeze_head,
        ],
      ]
    )
    for path in (
      self.cohort_run / "prepare.json" if self.cohort_run else None,
      self.neural_run / "extract.json" if self.neural_run else None,
      self.neural_run / "prepare.json" if self.neural_run else None,
      self.continuation,
    ):
      if path:
        self.external_identity.append([str(path), file_sha256(path)])
    self._sidecar = None
    self._current_stats = None

  def synthetic_records(self):
    records = super().synthetic_records()
    if self.diagnostic:
      for row in records:
        label = ["a", "n", "t͡ʃ"][row["synthetic_seed"] % 3]
        row["duration_sec"] = 0.3
        row["reference"] = [label]
        row["intervals"] = [
          {"kind": "known", "phone": label, "start_sec": 0, "end_sec": 0.3}
        ]
    return records

  def prepare(self):
    if self.synthetic:
      return super().prepare()
    prepare_path = self.cohort_run / "prepare.json"
    prepared_hash = file_sha256(prepare_path)
    receipt = _json(self.cohort_run / "workflow_state.json").get("prepare", {})
    if receipt.get("sha256") != prepared_hash:
      raise ValueError(
        "Phase 3B preparation artifact does not match its workflow receipt"
      )
    source = _json(prepare_path)
    held_out = set(source.get("held_out_languages", []))
    requested_held_out = set(
      self.config.get("language_transfer", {}).get("held_out", [])
    )
    if requested_held_out and requested_held_out != held_out:
      raise ValueError(
        "Use a Phase 3B cohort prepared with the requested held-out languages"
      )
    vocabulary, blank, spec = self._training_geometry()
    if list(vocabulary) != source.get("admission_vocabulary") or blank != source.get(
      "admission_blank_id"
    ):
      raise ValueError(
        "Phase 3B cohort vocabulary or blank differs from the pinned checkpoint"
      )
    admitted = [
      row
      for row in source["records"]
      if row["partition"] != "protected" or self.evaluate_protected
    ]
    protected = source.get("protected_identities", [])
    protected_ids = {identity["utt_id"] for identity in protected}
    clusters = {identity["recording_cluster"]: "protected" for identity in protected}
    for row in source["records"]:
      cluster = row["recording_cluster"]
      if clusters.setdefault(cluster, row["partition"]) != row["partition"] or (
        row["partition"] != "protected"
        and {row["utt_id"], row.get("parent_utt_id")} & protected_ids
      ):
        raise ValueError(
          "Phase 3B cohort records share a recording cluster across partitions"
        )
    candidates = [row for row in admitted if row["partition"] == "training"]
    counts = self._frame_counts(candidates, spec)
    train, report = admit_training(
      candidates,
      counts,
      vocabulary,
      blank,
      {
        "full_utterance": self.mode_settings.get("max_train_full"),
        "known_span": self.mode_settings.get("max_train_spans"),
      },
      self.seed,
    )
    records = list(train)
    partitions = ("training", "selection", "calibration", "development", "protected")
    for partition in () if self.diagnostic else partitions[1:]:
      records.extend(
        evaluation_sample(
          [row for row in admitted if row["partition"] == partition],
          self.mode_settings.get("evaluation_limits", {}).get(partition),
          self.seed,
        )
      )
    for partition in () if self.diagnostic else partitions[1:4]:
      if not any(row["partition"] == partition for row in records):
        raise ValueError(f"Phase 3B cohort input has no usable {partition} records")
    if len({row["utt_id"] for row in records}) != len(records):
      raise ValueError("Duplicate utterance IDs in Phase 3C membership")
    return {
      "records": records,
      "dataset_fingerprint": sha256_json(records),
      "partitions": {
        name: [row["utt_id"] for row in records if row["partition"] == name]
        for name in partitions
      },
      "articulatory_schema": source["articulatory_schema"],
      "training_supervision_audit": source["training_supervision_audit"],
      "training_admission": report,
      "training_frame_counts": {row["utt_id"]: counts[row["utt_id"]] for row in train},
      "admission_vocabulary": list(vocabulary),
      "admission_blank_id": blank,
      "held_out_languages": sorted(held_out),
      "protected_identities": protected,
      "phase3b_cohort_sha256": prepared_hash,
      "source_run": str(self.cohort_run),
    }

  def estimate(self):
    result = super().estimate()
    records = self._extraction_records()
    hop = self.acoustic_config.hop_sec
    width = sum(map(len, self.groups.values()))
    result["acoustic_estimated_uncompressed_bytes"] = AcousticCache.estimate_bytes(
      sum(int(np.ceil(row["duration_sec"] / hop)) for row in records),
      result["verified_frames"],
      width,
      len(records),
    )
    return result

  def extract(self):
    if not self.neural_run:
      return super().extract()
    state = _json(self.neural_run / "workflow_state.json")
    for stage in ("prepare", "extract"):
      if state.get(stage, {}).get("sha256") != file_sha256(
        self.neural_run / f"{stage}.json"
      ):
        raise ValueError(f"Phase 3B neural source {stage} artifact failed its receipt")
    original = _json(self.neural_run / "extract.json")
    if original["storage"] != "disk":
      raise ValueError("Reusing neural frames requires a persistent Phase 3B cache")
    codec = original["codec"]
    estimate = _json(self.root / "estimate.json")
    for key in ("vocabulary", "blank_id"):
      if codec[key] != estimate[key]:
        raise ValueError(f"Reused neural cache {key} differs")
    if codec["identity"].get("checkpoint_sha256") != estimate["checkpoint_sha256"]:
      raise ValueError("Reused neural cache has a different pinned checkpoint")
    if codec["identity"].get("target_settings", {}) != self.config.get("targets", {}):
      raise ValueError("Reused neural cache has different frame target settings")
    if any(
      codec["dimensions"].get(name) != width
      for name, width in estimate["dimensions"].items()
    ):
      raise ValueError(
        "Reused neural cache is missing verified representation dimensions"
      )
    prepared = _json(self.neural_run / "prepare.json")
    if (
      prepared["articulatory_schema"]
      != _json(self.root / "prepare.json")["articulatory_schema"]
    ):
      raise ValueError("Reused neural cache has different articulatory targets")
    source = {row["utt_id"]: _cohort_identity(row) for row in prepared["records"]}
    cache = self._disk_cache(codec)
    records = self._extraction_records()
    for row in records:
      if source.get(row["utt_id"]) != _cohort_identity(row) or not cache.has_valid(
        row["utt_id"]
      ):
        raise ValueError(f"Missing or incompatible reused neural entry {row['utt_id']}")
    codec["pretrained_head_sha256"] = None
    if any(
      self.use_pinned_head_initialization(spec) for spec in self.selected.values()
    ):
      if codec["dtype"] != "float32":
        raise ValueError("Pretrained-head initialization requires reused FP32 states")
      record = next(
        (row for row in records if estimate["frame_counts"][row["utt_id"]] > 0), None
      )
      if record is None:
        raise ValueError("Need valid final states to export the pretrained CTC head")
      codec["pretrained_head_sha256"] = self._export_pretrained_head(
        codec, cache.read(record["utt_id"])
      )
    return {
      "codec": codec,
      "storage": "disk",
      "neural_cache_reused": str(self.neural_run),
      "measured_cache_bytes": original["measured_cache_bytes"],
      "examples": len(records),
    }

  def _disk_cache(self, codec):
    if self.neural_run:
      path = self.neural_run / "representations"
      if not (path / "identity.json").is_file():
        raise ValueError("Phase 3B neural cache identity is missing")
      return RepresentationCache(path, identity=codec["identity"], dtype=codec["dtype"])
    return super()._disk_cache(codec)

  def _extract_item(self, record, codec, schema, *, samples=None):
    item = super()._extract_item(record, codec, schema, samples=samples)
    if self.synthetic and self.diagnostic:
      # Identical temporal geometry for every class. The single observation is
      # centered on the tone and admits exactly one CTC target token.
      middle = len(item["timestamps"]) // 2
      item["timestamps"] = np.array([record["duration_sec"] / 2], dtype=np.float64)
      item["valid_mask"] = item["valid_mask"][middle : middle + 1]
      item["representations"] = {
        name: values[middle : middle + 1]
        for name, values in item["representations"].items()
      }
      item["targets"] = {
        name: values[middle : middle + 1] for name, values in item["targets"].items()
      }
      for matrix in item["representations"].values():
        matrix.fill(0)
      for name, matrix in item["targets"].items():
        if name.endswith("_logits"):
          matrix.fill(0)
    return item

  def _frame_counts(self, records, spec):
    if self.synthetic and self.diagnostic:
      return {row["utt_id"]: 1 for row in records}
    return super()._frame_counts(records, spec)

  def _samples(self, row):
    if not self.synthetic:
      return _audio(row)
    time = np.arange(round(16000 * row["duration_sec"])) / 16000
    phones = ["a", "n", "t͡ʃ"]
    waveform = np.zeros(len(time), np.float32)
    for interval in row["intervals"]:
      use = (time >= interval["start_sec"]) & (time < interval["end_sec"])
      freq = [110, 205, 383][phones.index(interval["phone"])]
      waveform[use] = 0.6 * np.sin(2 * np.pi * freq * time[use])
    return waveform

  def _acoustic_reader(self, row):
    if self._sidecar is None:
      self._sidecar = AcousticCache(
        self.cache_root,
        self.acoustic_identity,
        **self.config.get("acoustic_cache", {}),
      )
    # Read stage metadata once, even when training from the streaming fallback.
    if not hasattr(self, "_acoustic_geometry"):
      self._acoustic_geometry = _json(self.root / "estimate.json")
    geometry = self._acoustic_geometry
    count = geometry["frame_counts"][row["utt_id"]]
    if self.synthetic:
      centers = (np.arange(count) + 0.5) * row["duration_sec"] / count
      field = 0.025
    else:
      field = geometry["receptive_field_samples"] / geometry["sample_rate"]
      centers = (
        np.arange(count) * geometry["stride_samples"] / geometry["sample_rate"]
        + field / 2
      )

    def measure():
      return self._measure(
        row, self._samples(row), centers, np.ones(count, bool), field
      )

    key = {
      "source": row.get("audio_sha256") or row["synthetic_seed"],
      "crop": row.get("native_crop"),
      "native_rate": row["source_sample_rate"],
      "centers": sha256_json(centers.tolist()),
      "field": field,
      "synthetic_diagnostic": self.synthetic and self.diagnostic,
    }
    return self._sidecar.get(key, measure)

  def _measure(self, record, samples, centers, mask, field):
    origin = _offset(record)
    raw = extract(
      samples,
      16000,
      self.acoustic_config,
      offset=origin,
      original={
        "sample_rate": record["source_sample_rate"],
        "crop_samples": record.get("native_crop"),
        "audio_sha256": record.get("audio_sha256"),
      },
    )
    return raw, align(
      raw, centers + origin, mask, method=self.alignment, receptive_field_sec=field
    )

  def acoustic(self):
    times = []
    before = (
      (self._sidecar.hits, self._sidecar.writes, self._sidecar.streamed)
      if self._sidecar
      else (0, 0, 0)
    )
    for row in self._extraction_records():
      if not any(spec["groups"] for spec in self.matrix.values()):
        break
      try:
        _, aligned = self._acoustic_reader(row)
      except (OSError, ValueError) as exc:
        raise ValueError(f"{row['utt_id']}: acoustic extraction failed: {exc}") from exc
      times.append(
        [aligned.metadata["extraction_seconds"], aligned.metadata["alignment_seconds"]]
      )
    if not times:
      return {"examples": 0}
    cache = self._sidecar
    return {
      "examples": len(times),
      "cache_hits": cache.hits - before[0],
      "shards_written": cache.writes - before[1],
      "streamed_examples": cache.streamed - before[2],
      "compressed_cache_bytes": cache.bytes,
      "total_acoustic_extraction_seconds": float(np.sum(times, axis=0)[0]),
      "total_alignment_seconds": float(np.sum(times, axis=0)[1]),
      "timing": "Sample compute times include previously cached observations",
    }

  def normalize(self):
    active = any(spec["groups"] for spec in self.matrix.values())
    records = (
      (
        row["partition"],
        row.get("speaker_id") if row.get("speaker_reliable") else None,
        self._acoustic_reader(row)[1],
      )
      for row in self._extraction_records()
      if active and row["partition"] == "training"
    )
    return fit(
      records,
      names=[name for group in self.groups.values() for name in group],
      seed=self.seed,
      **self.config.get("normalization", {}),
    )

  def _dataset(self, partition, *, include_spans=False, teacher=None, experiment=None):
    source = super()._dataset(
      partition, include_spans=include_spans, teacher=teacher, experiment=experiment
    )
    # Phase 3B shares epoch-zero validation for a final-head residual. Phase 3C
    # always constructs the experiment-specific validation dataset.
    if experiment is None:
      return source
    spec = self.matrix[experiment]
    if self._current_stats is None:
      self._current_stats = _json(self.root / "normalize.json")
    if spec["augment"] and partition == "training":
      codec = self._codec()
      schema = self._model_schema()
      conditions = self.config.get("augmentation", {}).get(
        "conditions", ["noise=15", "gain=-6"]
      )
      if not conditions or any(
        name.split("=")[0] not in {"gain", "noise", "reverberation", "lowpass"}
        for name in conditions
      ):
        raise ValueError("C10 requires length-preserving nuisance augmentation")
      geometry = _json(self.root / "estimate.json")
      frame_counts = geometry["frame_counts"]
      field = geometry.get("receptive_field_samples") or 400

      def augmented(row):
        number = int(sha256_json([self.seed, row["utt_id"], "augment"])[:8], 16)
        kind, strength = conditions[number % len(conditions)].split("=")
        audio = perturb(
          self._samples(row), 16000, kind, float(strength), seed=number
        ).samples
        item = self._extract_item(row, codec, schema, samples=audio)
        item["augmented_acoustics"] = self._measure(
          row, audio, item["timestamps"], item["valid_mask"], field / 16000
        )[1]
        return item

      source.cache = StreamingRepresentations(
        source.records,
        augmented,
        frame_counts=frame_counts,
        identity={
          "neural": source.cache.fingerprint,
          "conditions": conditions,
          "seed": self.seed,
        },
      )
    return AcousticDataset(
      source,
      self._acoustic_reader,
      spec,
      self._current_stats,
      self.seed,
      features=partition in {"development", "protected"},
    )

  def _model_schema(self):
    from src.phase3b.targets import ArticulatorySchema

    return ArticulatorySchema.from_dict(
      _json(self.root / "prepare.json")["articulatory_schema"]
    )

  def _model(self, name):
    model = super()._model(name)
    if self.continuation:
      codec = self._codec()
      checkpoint = torch.load(self.continuation, map_location="cpu", weights_only=False)
      if (
        checkpoint["vocabulary"] != codec["vocabulary"]
        or checkpoint["blank_id"] != codec["blank_id"]
      ):
        raise ValueError("Phase 3B checkpoint vocabulary or blank index differs")
      model.load_state_dict(checkpoint["model"], strict=True)
    model.add_acoustics(self.groups, self.matrix[name], self.encoder)
    if self.matrix[name]["parameter_match"]:
      spec = (
        self.matrix.get("C5")
        or select(["C5"], self.config.get("experiments", {}), continuation=False)["C5"]
      )
      compare = super()._model(name)
      neural = compare.trainable_parameters
      compare.add_acoustics(self.groups, spec, self.encoder)
      model.match_capacity(compare.trainable_parameters - neural)
    if self.freeze_head:
      model.ipa_head.requires_grad_(False)
    if not model.trainable_parameters:
      raise ValueError(
        f"{name} has no trainable parameters under the selected continuation policy"
      )
    return model

  def _optimization_settings(self, spec):
    result = super()._optimization_settings(spec)
    result.update(
      workers=0,
      match_full_update_budget=self.config["phase3c"].get("matched_updates", True),
    )
    if self.diagnostic and "diagnostic_learning_rate" in self.mode_settings:
      result["learning_rate"] = self.mode_settings["diagnostic_learning_rate"]
    path = self.root / "normalize.json"
    if path.is_file():
      result["acoustic_normalization_sha256"] = file_sha256(path)
    if self.continuation:
      result["continuation_checkpoint_sha256"] = file_sha256(self.continuation)
    return result

  def use_pinned_head_initialization(self, spec):
    return not self.continuation and super().use_pinned_head_initialization(spec)

  @torch.inference_mode()
  def verify_initial_head(self, spec, model, dataset, vocabulary, blank_id, a7):
    if model.fusion_mode == "acoustic_only":
      return False
    if not self.continuation:
      return super().verify_initial_head(spec, model, dataset, vocabulary, blank_id, a7)
    model.eval()
    for item in dataset:
      if not item["valid_mask"].any():
        continue
      batch = collate_sequences([item], inference=True)
      features, mask = batch["representations"], batch["mask"]
      timestamps = dict.fromkeys(features, batch["timestamps"])
      targets = batch["frame_targets"]
      base = targets.get("residual_base_logits", targets["original_final_logits"])
      original = model.predict(
        model.encode_neural(features, mask, timestamps), mask, base
      )
      actual = forward_batch(model, batch)
      torch.testing.assert_close(
        actual["ipa_logits"], original["ipa_logits"], rtol=0, atol=0
      )
      return True
    raise ValueError("Continuation validation requires at least one valid frame")

  def train(self):
    if not self.synthetic and not self.args.reviewed:
      raise ValueError(
        "Real training requires an explicit --reviewed Phase 3B architecture selection"
      )
    report = super().train()
    report["regime"] = "continuation" if self.continuation else "scratch"
    report["reference"] = self.reference
    codec = self._codec()
    a7 = [name for name in self.selected if self._a7(name) is not None]
    atomic_write_json(
      self.root / "deployment.json",
      {
        "acoustic_config": asdict(self.acoustic_config),
        "alignment": self.alignment,
        "normalization": _json(self.root / "normalize.json"),
        "checkpoint_sha256": codec["identity"].get("checkpoint_sha256"),
        "synthetic": self.synthetic,
        "reference": self.reference,
        "a7_experiments": a7,
        "a7": asdict(self._a7(a7[0])) if a7 else None,
      },
    )
    return report

  def robustness(self):
    from .reporting import robustness

    self._current_stats = _json(self.root / "normalize.json")
    return robustness(self)

  def profile(self):
    from .reporting import profile

    return profile(self)

  def evaluate(self):
    result = super().evaluate()
    records = [
      row for row in self._records() if row["partition"] == result["partition"]
    ]
    codec = self._codec()
    models = result["primary_greedy_results"]
    for group in (
      models,
      result["decoder_calibrated_results"],
      result["reference_controls"],
    ):
      for entry in group.values():
        if "rows" not in entry:
          continue
        rows = entry["rows"]
        rows = [
          {**row, **score_tokens(row["reference_tokens"], row["hypothesis_tokens"])}
          for row in rows
        ]
        entry.update(
          **recognition_summary(rows, codec["vocabulary"], codec["blank_id"]),
          **phone_analysis(rows, records),
          rows=rows,
        )
        entry["summary"] = summarize(rows)
        entry["per_cohort"] = {
          name: summarize([row for row in rows if row["cohort"] == name])
          for name in entry["per_cohort"]
        }
    repetitions = self.mode_settings.get("bootstrap_repetitions", 200)
    result["matched_acoustic_comparisons"] = {}
    if "C0" in models:
      baseline = models["C0"]["rows"]
      for name, entry in models.items():
        if name in {"B0", "C0"}:
          continue
        result["matched_acoustic_comparisons"][name] = {
          group: paired(
            [row for row in entry["rows"] if group == "all" or row["cohort"] == group],
            [row for row in baseline if group == "all" or row["cohort"] == group],
            repetitions=repetitions,
            seed=self.seed,
          )
          for group in ("all", *entry["per_cohort"])
        }
    base_name = self.augmentation_base
    if (
      "C10" in models
      and base_name in models
      and self.matrix["C10"] == {**self.matrix[base_name], "augment": True}
      and not self.matrix[base_name]["augment"]
    ):
      result["matched_augmentation_comparison"] = {
        "control": base_name,
        **paired(
          models["C10"]["rows"],
          models[base_name]["rows"],
          repetitions=repetitions,
          seed=self.seed,
        ),
      }
    return result

  def synthesis(self):
    result = _json(self.root / "evaluate.json")
    lines = [
      "# Phase 3C acoustic conditioning",
      "",
      f"Neural reference {self.reference}. Evaluation partition {result['partition']}.",
      "",
      "| Experiment | Micro PER | Full utterance PER | Known span PER | PFER |",
      "|---|---:|---:|---:|---:|",
    ]

    def percent(value):
      return "—" if value is None else f"{value:.2f}%"

    for name, report in result["primary_greedy_results"].items():
      micro = report["summary"]["micro"]
      cohorts = report.get("per_cohort", {})
      full = cohorts.get("full_utterance", {}).get("micro", {}).get("per")
      span = cohorts.get("known_span", {}).get("micro", {}).get("per")
      lines.append(
        f"| {name} | {percent(micro['per'])} | {percent(full)} | {percent(span)} | "
        f"{percent(micro['pfer'])} |"
      )
    lines.extend(
      ["", "Feature coverage and recording-cluster intervals are in evaluate.json."]
    )
    atomic_write_text(self.root / self.report_filename, "\n".join(lines) + "\n")
    return {"report": self.report_filename, "reference": self.reference}

  def run(self):
    if (
      not self.synthetic
      and not self.args.reviewed
      and not self.args.dry_run
      and (not self.args.stage or "train" in self.args.stage)
    ):
      raise ValueError(
        "Real training requires --reviewed after reviewing Phase 3B selection"
      )
    return super().run()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", default="configs/phase3c/workflow.toml")
  parser.add_argument(
    "--mode",
    choices=("smoke", "diagnostic", "pilot", "intermediate", "full"),
    default="smoke",
  )
  parser.add_argument("--output")
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--reference")
  parser.add_argument("--cohort-run")
  parser.add_argument("--neural-run")
  parser.add_argument("--acoustic-cache-dir")
  parser.add_argument("--initialize-from")
  parser.add_argument("--freeze-head", action="store_true")
  parser.add_argument("--reviewed", action="store_true")
  parser.add_argument("--phase3a-artifact-dir")
  parser.add_argument("--storage", choices=("auto", "disk", "stream"))
  parser.add_argument("--synthetic", action="store_true")
  parser.add_argument("--resume", action="store_true")
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("--evaluate-protected", action="store_true")
  parser.add_argument("--stage", action="append", choices=tuple(Workflow.stages))
  parser.add_argument("--experiment", action="append")
  parser.set_defaults(recipe=None)
  print(json.dumps(Workflow(parser.parse_args()).run(), indent=2))


if __name__ == "__main__":
  main()
