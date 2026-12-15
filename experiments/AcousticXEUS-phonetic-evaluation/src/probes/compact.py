"""Fuse frozen extraction and alignment with one durable projected shard per clip."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from src.artifacts import atomic_savez, atomic_write_json, sha256_json
from src.audio import load_audio
from src.config import configure_caches, file_sha256
from src.diagnostics import acoustic_features
from src.models import phoneticxeus
from src.probes import alignment, storage
from src.representations import extraction

SCHEMA = "doreco_compact_alignment_v1"


def _read(path: Path) -> dict:
  return json.loads(path.read_text())


def _acoustic_index(
  path: Path | None, manifest_sha: str, config, implementation: str
) -> dict:
  if path is None:
    return {}
  report = _read(path)
  if (
    report["manifest_sha256"],
    report["configuration_fingerprint"],
    report.get("implementation_sha256"),
  ) != (
    manifest_sha,
    config.fingerprint,
    implementation,
  ):
    raise ValueError("Acoustic cache corpus, configuration or implementation differs")
  entries = {row["utt_id"]: row for row in report["index"]}
  if len(entries) != len(report["index"]) or any(
    "sha256" not in item for item in entries.values()
  ):
    raise ValueError(
      "Acoustic cache needs unique entries with verified shard checksums"
    )
  return entries


def _extract_acoustic(
  key: str,
  audio_sha: str,
  waveform,
  path: Path,
  config,
  entries: dict,
  implementation: str,
) -> dict:
  if item := entries.get(key):
    if file_sha256(item["path"]) != item["sha256"]:
      raise ValueError(f"{key}: altered acoustic cache shard")
    with np.load(item["path"], allow_pickle=False) as archive:
      if (
        str(archive["source_audio_sha256"]),
        str(archive["configuration_fingerprint"]),
        str(archive["implementation_sha256"]),
      ) != (
        audio_sha,
        config.fingerprint,
        implementation,
      ):
        raise ValueError(f"{key}: stale acoustic cache shard")
      return dict(archive)
  audio = (
    waveform
    if config.sample_rate == waveform.sample_rate
    else load_audio(path, config.sample_rate)
  )
  return acoustic_features.extract_acoustic_features(
    audio.samples, audio.sample_rate, config
  )


def _entry(directory: Path, expected: dict) -> tuple[dict, dict]:
  path = directory / "aligned.npz"
  if not (path.is_file() and (directory / "receipt.json").is_file()):
    raise ValueError(f"Incomplete compact shard: {directory}")
  receipt = _read(directory / "receipt.json")
  if receipt["inputs"] != expected or file_sha256(path) != receipt["sha256"]:
    raise ValueError(f"Stale or corrupted compact shard: {directory}")
  audit = receipt["audit"]
  with np.load(path, allow_pickle=False) as archive:
    if (
      str(archive["identity"]) != sha256_json(expected)
      or json.loads(str(archive["audit"])) != audit
    ):
      raise ValueError(f"Compact shard disagrees with its receipt: {directory}")
  return _index_item(path, expected, receipt["sha256"], audit), audit


def _index_item(path: Path, expected: dict, digest: str, audit: dict) -> dict:
  return {
    "utt_id": expected["utt_id"],
    "path": str(path.resolve()),
    "sha256": digest,
    "identity": sha256_json(expected),
    "frames": audit["counts"]["common_frames"],
    "phones": audit["counts"]["common_phones"],
  }


def align_manifest(
  records,
  rows: list[dict],
  output: Path,
  config: dict,
  *,
  manifest_sha: str,
  annotation_sha: str,
  run_identity: str,
  guard: storage.StorageGuard,
  retain_logits: bool,
  acoustic_index: Path | None,
  progress_every: int,
  estimated_predictions: int,
) -> dict:
  started = perf_counter()
  layers = config["extraction"]["layers"]
  verification = config["extraction"]["verify_logits_examples"]
  if verification < 1:
    raise ValueError(
      "Compact extraction requires logits equivalence on at least one clip"
    )
  settings, seed = config["alignment"], config["experiment"]["seed"]
  acoustics = acoustic_features.AcousticConfig(**config.get("acoustic", {}))
  acoustic_implementation = acoustic_features.implementation_fingerprint()
  caches = _acoustic_index(
    acoustic_index, manifest_sha, acoustics, acoustic_implementation
  )
  model_receipt = output / "compact_identity.json"
  provenance = {
    "schema": SCHEMA,
    "workflow": run_identity,
    "manifest_sha256": manifest_sha,
    "annotations_sha256": annotation_sha,
    "layers": layers,
    "model_config": config["model"],
    "device_request": config["device"]["type"],
    "precision": config["precision"],
    "acoustic": asdict(acoustics),
    "alignment": settings,
    "seed": seed,
    "verify_logits_examples": verification,
    "retain_logits": retain_logits,
    "acoustic_index_sha256": file_sha256(acoustic_index) if acoustic_index else None,
    "implementations": {
      "acoustics": acoustic_implementation,
      "extraction": file_sha256(extraction.__file__),
      "model_wrapper": file_sha256(phoneticxeus.__file__),
      "alignment": file_sha256(alignment.__file__),
    },
    "dependencies": {
      name: version(name)
      for name in ("numpy", "scipy", "torch", "praat-parselmouth", "soundfile")
    },
  }
  model_state = _read(model_receipt) if model_receipt.is_file() else None
  if model_state and model_state["inputs"] != provenance:
    raise ValueError(
      "Compact extraction identity changed. Use the original settings or a new output."
    )
  shard_root = output / "shards"
  if model_state is None and shard_root.exists() and any(shard_root.iterdir()):
    raise ValueError("Compact shards lack a model receipt")
  recognizer = None
  identity = sha256_json(model_state) if model_state else None
  summary = alignment.AlignmentSummary()
  resumed = 0
  cached_bytes = 0
  output.mkdir(parents=True, exist_ok=True)
  guard.admit(0, "starting compact extraction")
  for position, (record, row) in enumerate(zip(records, rows, strict=True)):
    path = Path(record.audio_path)
    digest = file_sha256(path)
    if (record.utt_id, record.audio_sha256) != (
      row["utt_id"],
      row["audio_sha256"],
    ) or digest != row["audio_sha256"]:
      raise ValueError(f"{record.utt_id}: corpus audio fingerprint mismatch")
    directory = shard_root / sha256_json(record.utt_id)
    if directory.exists():
      expected = {"run": identity, "utt_id": record.utt_id, "audio_sha256": digest}
      item, audit = _entry(directory, expected)
      resumed += 1
    else:
      if recognizer is None:
        configure_caches(config)
        recognizer = extraction.recognizer_from_config(config)
        checkpoint = recognizer.verify_checkpoint()
        model = recognizer.metadata.to_dict()
        if model_state and (model_state["checkpoint_sha256"], model_state["model"]) != (
          checkpoint,
          model,
        ):
          raise ValueError("Loaded model differs from the completed compact shards")
      audio = load_audio(path, 16_000)
      values, logits, metadata = extraction.extract_clip(
        recognizer,
        audio,
        tuple(layers),
        verify_logits=position < verification,
        utt_id=record.utt_id,
      )
      if set(values) != set(layers) or any(
        matrix.dtype != np.float32 for matrix in values.values()
      ):
        raise ValueError(
          f"{record.utt_id}: extraction did not return configured FP32 layers"
        )
      dims = {layer: values[layer].shape[1] for layer in layers}
      if model_state is None:
        model_state = {
          "inputs": provenance,
          "checkpoint_sha256": checkpoint,
          "model": model,
          "dimensions": dims,
          "matched_widths": alignment.matched_widths(dims, settings),
        }
        guard.admit(32768, "publishing compact model identity")
        atomic_write_json(model_receipt, model_state)
        guard.committed(model_receipt)
        identity = sha256_json(model_state)
      if dims != model_state["dimensions"]:
        raise ValueError(
          f"{record.utt_id}: representation width changed across examples"
        )
      features = _extract_acoustic(
        record.utt_id, digest, audio, path, acoustics, caches, acoustic_implementation
      )
      arrays, audit = alignment.align_clip(
        row,
        values,
        metadata,
        features,
        model_state["matched_widths"],
        settings,
        seed,
      )
      del values, features
      if retain_logits:
        arrays["logits"] = logits
      del logits
      expected = {"run": identity, "utt_id": record.utt_id, "audio_sha256": digest}
      arrays["identity"] = np.asarray(sha256_json(expected))
      arrays["audit"] = np.asarray(json.dumps(audit))
      guard.admit(
        storage.npz_write_bound(arrays) + 32768,
        f"writing compact shard {record.utt_id}",
      )
      shard_root.mkdir(parents=True, exist_ok=True)
      with TemporaryDirectory(prefix=".pending-", dir=shard_root) as tmp:
        stage = Path(tmp) / "shard"
        archive = atomic_savez(stage / "aligned.npz", **arrays)
        with archive.open("rb") as handle:
          os.fsync(handle.fileno())
        checksum = file_sha256(archive)
        atomic_write_json(
          stage / "receipt.json",
          {"inputs": expected, "sha256": checksum, "audit": audit},
        )
        stage.rename(directory)
      guard.committed(directory)
      item = _index_item(directory / "aligned.npz", expected, checksum, audit)
    summary.add(item, audit)
    cached_bytes += storage.allocated(directory)
    completed = position + 1
    if completed % progress_every == 0 or completed == len(records):
      projected = round(cached_bytes * len(records) / completed)
      guard.progress(
        completed=completed,
        total=len(records),
        started=started,
        resumed=resumed,
        projected=projected,
        projected_final=guard.used - cached_bytes + projected + estimated_predictions,
        phase="extract_align",
      )
  report = summary.report(
    identity, layers, model_state["dimensions"], model_state["matched_widths"]
  )
  guard.admit(
    len(json.dumps(report).encode()) * 2 + 8192, "publishing compact alignment index"
  )
  atomic_write_json(output / "aligned.index.json", report)
  atomic_write_json(
    output / "compact_completion.json",
    {
      "run": identity,
      "index_sha256": file_sha256(output / "aligned.index.json"),
    },
  )
  guard.refresh()
  return report


def validate_index(root: Path, *, manifest_sha: str, annotation_sha: str) -> dict:
  model = _read(root / "compact_identity.json")
  completion = _read(root / "compact_completion.json")
  path = root / "aligned.index.json"
  report = _read(path)
  inputs = model["inputs"]
  if (
    (manifest_sha, annotation_sha)
    != (inputs["manifest_sha256"], inputs["annotations_sha256"])
    or (completion["run"], completion["index_sha256"])
    != (sha256_json(model), file_sha256(path))
    or report["identity"] != completion["run"]
  ):
    raise ValueError("Stale or corrupted compact alignment index")
  return report
