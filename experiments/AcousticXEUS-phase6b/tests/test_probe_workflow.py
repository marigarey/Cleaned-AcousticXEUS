import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from src.artifacts import atomic_write_json, sha256_json
from src.config import file_sha256
from src.datasets.manifest import ManifestRecord, load_manifest, write_manifest
from src.datasets.partial_reference import build_benchmark, read_rows, write_rows
from src.models.phoneticxeus import CHECKPOINT_SHA256
from src.probes import compact, corpus, storage, workflow
from src.probes.alignment import align_clip
from src.probes.equivalence import compare
from src.probes.matrices import RandomRows
from src.probes.targets import ACOUSTIC_COLUMNS, acoustic_baseline_columns
from src.probes.training import fit_batched_probe


def _alias(index: int, partition: str, **overrides):
  return {
    "utt_id": str(index),
    "recording_id": f"r{index}",
    "source_recording_sha256": f"source{index}",
    "audio_sha256": f"bytes{index}",
    "decoded_pcm_fingerprint": f"pcm{index}",
    "speaker_id": f"s{index}",
    "speaker_reliable": True,
    "language": f"l{index}",
    "requested_partition": partition,
    **overrides,
  }


@pytest.mark.parametrize(
  "field",
  [
    "speaker_id",
    "recording_id",
    "source_recording_sha256",
    "audio_sha256",
    "decoded_pcm_fingerprint",
    "language",
  ],
)
def test_partition_group_aliases_cannot_cross_frozen_holdout(field):
  train = _alias(1, "train")
  bridge = _alias(2, "auto", **{field: train[field]})
  frozen = _alias(3, "test", audio_sha256=bridge["audio_sha256"])
  with pytest.raises(ValueError, match="Partition conflict"):
    corpus.isolate(
      [train, bridge, frozen],
      seed=0,
      language_disjoint=field == "language",
      validation_fraction=0.1,
      test_fraction=0.1,
    )


def test_missing_speaker_still_enforces_recording_isolation():
  first = _alias(1, "train", speaker_id=None, speaker_reliable=False)
  second = _alias(2, "test", speaker_id=None, speaker_reliable=False)
  settings = {
    "seed": 0,
    "language_disjoint": False,
    "validation_fraction": 0.1,
    "test_fraction": 0.1,
  }
  assert corpus.isolate([first, second], **settings) == ["train", "test"]
  with pytest.raises(ValueError, match="Partition conflict"):
    corpus.isolate(
      [first, {**second, "recording_id": first["recording_id"]}], **settings
    )


def test_different_grids_and_unknown_intervals_use_common_membership():
  centers = np.arange(0.01, 0.20, 0.01)
  acoustic = {
    name: np.ones(len(centers))
    for name in ACOUSTIC_COLUMNS
    if name not in {"f1_hz", "f2_hz", "f3_hz", "f4_hz"}
  }
  acoustic.update(
    frame_center_seconds=centers,
    formants_hz=np.ones((len(centers), 4)) * 700,
    formant_reliability=np.ones((len(centers), 4)),
    voicing_probability=np.ones(len(centers)),
  )
  acoustic["f0_hz"][1] = np.nan
  data = {
    "duration_sec": 0.21,
    "intervals": [
      {"start_sec": 0, "end_sec": 0.07, "kind": "known", "phone": "a"},
      {"start_sec": 0.07, "end_sec": 0.12, "kind": "unknown", "phone": None},
      {"start_sec": 0.12, "end_sec": 0.20, "kind": "known", "phone": "t͜s"},
    ],
  }

  def grid(step, count):
    return {
      "frame_timestamps_seconds": 0.0125 + step * np.arange(count),
      "frame_stride_seconds": step,
      "receptive_field_seconds": 0.025,
      "validity_mask": [True] * (count - 1) + [False],
    }

  grids = {"a": grid(0.02, 10), "b": grid(0.04, 5)}
  result, report = align_clip(
    data,
    {"a": np.ones((10, 4)), "b": np.ones((5, 7))},
    {"layer_grids": grids},
    acoustic,
    {"frame": 3, "phone": 4},
    {
      "require_phone_contained_rf": False,
      "formant_reliability_min": 0.5,
      "boundary_tolerance_sec": 0.015,
      "pool_std": True,
    },
    0,
  )
  assert result["frame_rep_a"].shape == result["frame_rep_b"].shape
  assert result["phone_rep_a"].shape == result["phone_rep_b"].shape == (2, 4)
  assert not np.any(
    (result["frame_timestamps"] >= 0.07) & (result["frame_timestamps"] < 0.12)
  )
  assert "boundary" not in result["frame_target_boundary"]
  assert report["unsupported_ipa"] == {"t͜s": 1}
  assert np.isnan(result["frame_target_f0_hz"]).any()
  assert np.isfinite(result["phone_target_f1_hz"]).all()
  assert np.isnan(result["phone_target_f1_reliable_vowel_hz"][1])


def test_train_only_target_normalization_and_acoustic_control():
  x = np.arange(9, dtype=float)[:, None]
  y = np.array([0.0, 1, 2, 3, 4, 5, 100, 200, 300])
  indices = {
    "train": np.arange(3),
    "validation": np.arange(3, 6),
    "test": np.arange(6, 9),
  }
  metrics, _ = fit_batched_probe(
    x.__getitem__,
    y,
    indices,
    task="regression",
    regularizations=[0.1, 1.0],
    batch_size=2,
  )
  changed = y.copy()
  changed[indices["test"]] *= 2
  comparison, _ = fit_batched_probe(
    x.__getitem__,
    changed,
    indices,
    task="regression",
    regularizations=[0.1, 1.0],
    batch_size=2,
  )
  assert metrics["selected_regularization"] == comparison["selected_regularization"]
  assert metrics["train_target_mean"] == comparison["train_target_mean"] == 1
  for target, forbidden in (
    ("f0_hz", {"f0_hz", "hnr_db"}),
    ("rms_energy", {"rms_energy", "intensity_dbfs"}),
    ("f2_reliable_vowel_hz", {f"f{i}_hz" for i in range(1, 5)}),
  ):
    assert (
      not {ACOUSTIC_COLUMNS[i] for i in acoustic_baseline_columns(target)} & forbidden
    )


def _archived_fixture(root: Path, partition: str, offset: int) -> tuple[Path, Path]:
  manifest = root / f"{partition}.jsonl"
  path = root / f"{partition}-supervision.jsonl"
  records, archived = [], []
  rate = 16000
  for index in range(offset, offset + 2):
    audio = root / f"r{index}.wav"
    time = np.arange(rate) / rate
    samples = (0.13 * np.sin(2 * np.pi * (120 + 15 * index) * time)).astype(np.float32)
    wavfile.write(audio, rate, samples)
    records.append(
      ManifestRecord(
        f"u{index}",
        audio.name,
        "doreco",
        f"l{partition}",
        f"s{index}",
        partition,
        None,
        1,
      )
    )
    annotations, labels, raw = [], [], []
    for start, stop, phone in (
      (0, 0.1, "<unk>"),
      (0.1, 0.35, "a"),
      (0.35, 0.61, "b"),
      (0.61, 0.9, "a"),
      (0.9, 1.0, "<unk>"),
    ):
      timing = {"start_seconds": start, "end_seconds": stop}
      annotations.append({**timing, "label": phone})
      labels.append(
        {
          **timing,
          "label": {
            "original": phone,
            "category": "unknown" if phone == "<unk>" else "phone",
            "tokenization": {"tokens": [{"kind": "segment", "text": phone}]},
          },
        }
      )
      raw.append({"row": {"start": str(start), "end": str(stop), "ph": phone}})
    archived.append(
      {
        "schema": "wav2ipa-doreco-supervision-v1",
        "wav2ipa_manifest_fingerprint": "f" * 64,
        "utt_id": f"u{index}",
        "audio_sha256": file_sha256(audio),
        "recording_id": f"r{index}",
        "source_recording_sha256": file_sha256(audio),
        "source_annotation_sha256": "a" * 64,
        "sample_rate": rate,
        "source_recording_frames": rate,
        "source_start_sample": 0,
        "source_end_sample": rate,
        "timestamp_coordinate_system": "frozen_clip_seconds",
        "source_phone_rows": raw,
        "speaker_id": f"s{index}",
        "language": f"l{partition}",
        "supervision": {
          "example_id": f"u{index}",
          "phone_annotations": {"annotations": annotations},
          "harmonized_labels": {"phones": labels},
        },
      }
    )
  write_manifest(records, manifest)
  write_rows(
    path, [{**row, "frozen_manifest_sha256": file_sha256(manifest)} for row in archived]
  )
  return manifest, path


class FixtureEncoder:
  metadata = SimpleNamespace(
    to_dict=lambda: {"checkpoint_sha256": "a" * 64, "device": "cpu"}
  )

  def verify_checkpoint(self):
    return "a" * 64

  def extract_representations(self, samples, rate, *, layers):
    representations, grids = {}, {}
    for index, layer in enumerate(layers):
      step = 320 * (index + 1)
      starts = np.arange(0, len(samples) - 400 + 1, step)
      centers = (starts + 200) / rate
      windowed = np.asarray([samples[start : start + 400] for start in starts])
      width = 1024 - 32 * index
      rng = np.random.default_rng(index + 8)
      representations[layer] = (
        rng.standard_normal((len(centers), width)).astype(np.float32)
        + windowed.std(axis=1)[:, None]
      )
      grids[layer] = {
        "frame_timestamps_seconds": centers.tolist(),
        "frame_stride_seconds": step / rate,
        "receptive_field_seconds": 0.025,
        "validity_mask": [True] * len(centers),
      }
    return representations, self.frame_logits(samples, rate), {"layer_grids": grids}

  def frame_logits(self, samples, rate):
    return np.zeros((len(samples) // 320, 2), dtype=np.float32)


@pytest.mark.parametrize("recordings", [1, 2])
def test_unified_workflow_with_archived_dev_recovered_test_and_resume(
  tmp_path, monkeypatch, recordings
):
  from src.representations import extraction

  monkeypatch.setattr(extraction, "recognizer_from_config", lambda _: FixtureEncoder())
  monkeypatch.setattr(workflow, "configure_caches", lambda _: None)
  monkeypatch.setattr(compact, "configure_caches", lambda _: None)
  train, train_sup = _archived_fixture(tmp_path, "train", 1)
  dev, dev_sup = _archived_fixture(tmp_path, "validation", 3)
  frozen, frozen_sup = _archived_fixture(tmp_path, "test", 5)
  benchmark = tmp_path / "benchmark"
  build_benchmark(
    frozen, frozen_sup, benchmark, expected_frozen_sha256=file_sha256(frozen)
  )
  recipe = tmp_path / "corpus.toml"
  recipe.write_text(
    "".join(
      f'[[sources]]\nkind="{kind}"\npartition="{partition}"\nmanifest="{path}"\nsupervision="{sup}"\n'
      for kind, partition, path, sup in (
        ("archive", "train", train, train_sup),
        ("archive", "validation", dev, dev_sup),
        ("protect", "test", frozen, frozen_sup),
      )
    )
    + f'[[sources]]\nkind="recovered"\nmanifest="{benchmark / "spans.jsonl"}"\n'
    + f'lineage="{benchmark / "span_lineage.jsonl"}"\n'
    + f'partial="{benchmark / "partial.jsonl"}"\nfrozen_parent="{frozen}"\n'
  )
  baseline = Path("configs/phase2/probes.toml").read_text()
  config = tmp_path / "probes.toml"
  lines = []
  replacements = {
    "regression": '["f0_hz", "phone_duration_sec"]',
    "classification": '["phone_identity", "boundary"]',
    "bootstrap_repetitions": "20",
    "max_dimension": "8",
  }
  for line in baseline.splitlines():
    name = line.partition("=")[0].strip()
    lines.append(f"{name} = {replacements[name]}" if name in replacements else line)
  config.write_text("\n".join(lines))
  errors = tmp_path / "errors.jsonl"
  test_records = load_manifest(benchmark / "spans.jsonl")
  write_rows(
    errors,
    [
      {
        "utt_id": record.utt_id,
        "audio_sha256": record.audio_sha256,
        "reference_tokens": record.original_phone_tokens,
        "alignment": [
          {
            "reference_index": i,
            "reference_phone": p,
            "operation": "deletion" if i == 1 else "match",
          }
          for i, p in enumerate(record.original_phone_tokens)
        ],
      }
      for record in test_records
    ],
  )
  contexts = tmp_path / "ctc"
  lineage = read_rows(benchmark / "span_lineage.jsonl")
  atomic_write_json(
    contexts / "identity.json",
    {
      "checkpoint_sha256": CHECKPOINT_SHA256,
      "input_sha256": {"spans": file_sha256(benchmark / "spans.jsonl")},
    },
  )
  for r in test_records:
    link = lineage[r.utt_id]
    origin = link["parent_start_sample"] / link["sample_rate"]
    supports = []
    operations = []
    for i, interval in enumerate(link["phone_intervals_in_parent_sec"]):
      support = 0.2 if i == 1 else 0.8
      supports.append(
        {
          "phone": interval["phone"],
          "start_in_target_sec": max(0, interval["start_sec"] - origin),
          "end_in_target_sec": min(r.duration_sec, interval["end_sec"] - origin),
          "vocabulary_supported": True,
          "frames": 5,
          "argmax_frames": int(i != 1),
          "mean_posterior": support,
          "peak_posterior": support + 0.05,
        }
      )
      operations.append(
        {"deletion": int(i == 1), "match": int(i != 1), "substitution": 0}
      )
    layer = {
      "reference_phone_support": supports,
      "mean_max_nonblank_probability": 0.7,
      "scores": {"target_frames": {"phone_operations": operations}},
    }
    atomic_write_json(
      contexts / "spans" / f"{sha256_json(r.utt_id)}.json",
      {
        "utt_id": r.utt_id,
        "audio_sha256": r.audio_sha256,
        "source_recording_sha256": link["source_recording_sha256"],
        "conditions": {
          "original": {"layers": dict.fromkeys(("4", "8", "12", "final"), layer)}
        },
      },
    )
  validated = tmp_path / "validated"
  workflow.run(
    config,
    recipe,
    validated,
    stage="build",
    pilot_recordings=recordings,
    language_disjoint=True,
  )
  root = tmp_path / "workflow"
  workflow.run(
    config,
    None,
    root,
    reuse_corpus=validated,
    error_alignments=errors,
    context_results=contexts,
    measure=True,
  )
  report = json.loads((root / "reports/report.json").read_text())
  assert report["corpus"]["language_disjoint"]
  assert report["corpus"]["coverage"]["test"]["recordings"] == recordings
  assert (
    report["fit"]["probes"]["phone"]["phone_identity"]["paired_layer_effects"][
      "recordings"
    ]
    == recordings
  )
  assert report["phone_errors"]["outcomes"] == {
    "deletion": recordings,
    "match": 2 * recordings,
  }
  association = report["phone_errors"]["associations"]["ctc_reference_peak_posterior"][
    "deletion"
  ]
  assert association["rho"] == pytest.approx(-1)
  joined = read_rows(validated / "corpus.jsonl")
  assert {row["split"] for row in joined.values()} == {"train", "validation", "test"}
  assert (root / "reports/metrics.csv").is_file() and (
    root / "reports/phone-classification.svg"
  ).is_file()
  compact_root = tmp_path / "compact"
  corpus_hashes = {
    name: file_sha256(validated / name)
    for name in ("corpus.jsonl", "annotations.jsonl", "corpus_report.json")
  }
  arguments = {
    "compact": True,
    "reuse_corpus": validated,
    "error_alignments": errors,
    "context_results": contexts,
    "device": "cpu",
  }
  # Exercise an interruption after one committed clip, including the first
  # upstream logits-equivalence check, on the smaller smoke cohort.
  if recordings == 1:
    arguments["acoustic_cache"] = root / "acoustics/features.index.json"
    with pytest.raises(storage.StorageLimitError, match="Minimum free space"):
      workflow.run(
        config,
        None,
        tmp_path / "too-full",
        stage="extract",
        compact=True,
        reuse_corpus=validated,
        min_free_gib=1e6,
      )
    assert not (tmp_path / "too-full/aligned").exists()
    ordinary = extraction.extract_clip
    calls = []

    def interrupt(*args, **kw):
      calls.append(kw["utt_id"])
      if len(calls) == 2:
        raise KeyboardInterrupt
      return ordinary(*args, **kw)

    monkeypatch.setattr(extraction, "extract_clip", interrupt)
    with pytest.raises(KeyboardInterrupt):
      workflow.run(config, None, compact_root, stage="extract", **arguments)
    assert len(list((compact_root / "aligned/shards").glob("*/receipt.json"))) == 1
    assert not (compact_root / "aligned/aligned.index.json").exists()
    resumed = []

    def extract(*args, **kw):
      resumed.append(kw["utt_id"])
      return ordinary(*args, **kw)

    monkeypatch.setattr(extraction, "extract_clip", extract)
    workflow.run(config, None, compact_root, stage="extract", resume=True, **arguments)
    present = storage.allocated(compact_root)
    with pytest.raises(
      storage.StorageLimitError, match="reserving temporary fit matrices"
    ):
      workflow.run(
        config,
        None,
        compact_root,
        stage="fit",
        resume=True,
        max_storage_gib=(present + 1) / storage.GIB,
        **arguments,
      )
    assert not list(compact_root.glob(".probe-fit-*"))
    assert not (compact_root / "fit/index.json").exists()
  workflow.run(
    config, None, compact_root, measure=True, resume=recordings == 1, **arguments
  )
  if recordings == 1:
    assert calls[0] not in resumed and len(resumed) == len(joined) - 1
  assert corpus_hashes == {
    name: file_sha256(validated / name) for name in corpus_hashes
  }
  assert compare(root, compact_root, seed=0)["exact"]
  for name in ("representations", "acoustics", "matrices"):
    assert not (compact_root / name).exists()
  assert not list(compact_root.glob(".probe-fit-*"))
  assert (compact_root / "resources-all.json").is_file()
  with np.load(
    next(compact_root.glob("aligned/shards/*/aligned.npz")), allow_pickle=False
  ) as shard:
    assert "logits" not in shard
    assert shard["frame_rep_input_acoustic"].dtype == np.float32
  monkeypatch.setattr(
    extraction,
    "recognizer_from_config",
    lambda _: pytest.fail("Resumed extraction loaded the encoder"),
  )
  workflow.run(
    config,
    None,
    root,
    reuse_corpus=validated,
    error_alignments=errors,
    context_results=contexts,
  )
  assert json.loads((root / "reports/report.json").read_text()) == report
  workflow.run(config, None, compact_root, resume=True, **arguments)
  shard = next(compact_root.glob("aligned/shards/*/aligned.npz"))
  shard.write_bytes(shard.read_bytes() + b"changed")
  with pytest.raises(ValueError, match="corrupted compact shard"):
    workflow.run(config, None, compact_root, stage="extract", resume=True, **arguments)
  test_audio = Path(
    next(r["audio_path"] for r in joined.values() if r["split"] == "test")
  )
  test_audio.write_bytes(test_audio.read_bytes() + b"changed")
  with pytest.raises(ValueError, match="audio fingerprint mismatch"):
    workflow.run(
      config,
      None,
      root,
      stage="extract",
      reuse_corpus=validated,
    )


def test_random_rows_match_original_with_sparse_and_reordered_batches():
  from src.probes.controls import random_representations

  ids = np.array([0, 0, 0, 2, 3, 3])
  for level in ("frame", "phone"):
    seed = 31
    width = 7
    counts = np.bincount(ids, minlength=4)
    dense = np.concatenate(
      [
        random_representations((int(n), width), seed + 2 * row + int(level == "phone"))
        for row, n in enumerate(counts)
      ]
    )
    partial = np.array([5, 3, 0, 2, 3])
    np.testing.assert_array_equal(
      RandomRows(ids, 4, width, seed, level)[partial], dense[partial]
    )


def test_disk_budget_stops_before_write_and_detects_external_pressure(
  tmp_path, monkeypatch
):
  guard = storage.StorageGuard(tmp_path, maximum=65536 / storage.GIB, minimum_free=None)
  with pytest.raises(storage.StorageLimitError, match="budget"):
    guard.admit(65537, "writing shard")
  assert not list(tmp_path.iterdir())
  free = [100]
  monkeypatch.setattr(
    storage.shutil, "disk_usage", lambda _: SimpleNamespace(free=free[0])
  )
  guard = storage.StorageGuard(tmp_path, maximum=None, minimum_free=50 / storage.GIB)
  guard.admit(25, "first shard")
  free[0] = 60
  with pytest.raises(storage.StorageLimitError, match="Minimum free space"):
    guard.admit(25, "second shard")
