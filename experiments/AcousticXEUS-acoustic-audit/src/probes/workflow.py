"""Build, extract, align, fit and report held-out DoReCo representation probes."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from src.artifacts import atomic_write_json, sha256_json
from src.config import configure_caches, file_sha256, load_toml
from src.datasets.manifest import load_manifest, write_manifest
from src.datasets.partial_reference import read_rows, write_rows
from src.diagnostics import acoustic_features
from src.models.phoneticxeus import MODEL_ID, MODEL_REVISION
from src.probes import alignment, corpus, matrices, reporting, storage
from src.probes import compact as fused
from src.probes.run import run_sharded
from src.representations import extraction

SCHEMA = "doreco_frozen_representation_probes_v1"
STAGES = ("build", "estimate", "extract", "align", "fit", "report")


def _read(path: Path) -> dict:
  if not path.is_file():
    raise ValueError(f"Missing prerequisite: {path}")
  return json.loads(path.read_text())


def _expand_sources(recipe: dict) -> dict:
  for source in recipe["sources"]:
    for key in ("manifest", "lineage", "partial", "frozen_parent", "supervision"):
      if key in source:
        value = os.path.expandvars(source[key])
        if "$" in value:
          raise ValueError(f"Unset environment variable in corpus {key}: {source[key]}")
        source[key] = value
  return recipe


def _check_settings(config: dict) -> None:
  layers = config["extraction"]["layers"]
  if not layers or len(layers) != len({alignment.rep_key(layer) for layer in layers}):
    raise ValueError("Select unique representation layers")
  for task, allowed in (
    ("regression", alignment.NUMERIC),
    ("classification", alignment.CLASS),
  ):
    selected = config["targets"][task]
    if not set(selected) <= set(allowed) or len(set(selected)) != len(selected):
      raise ValueError(f"Unsupported or duplicate {task} target")
  probe = config["probe"]
  if (
    probe["type"] != "linear"
    or not probe["regularization"]
    or not all(0 < value < float("inf") for value in probe["regularization"])
    or probe["batch_size"] < 1
    or probe["bootstrap_repetitions"] < 1
  ):
    raise ValueError("Use positive regularizations, batch size and bootstrap draws")
  if not (
    config["alignment"]["max_dimension"] > 0
    and 0 <= config["alignment"]["formant_reliability_min"] <= 1
    and 0 < config["alignment"]["boundary_tolerance_sec"] < 0.2
  ):
    raise ValueError("Invalid frame alignment settings")


def _model_config(config: dict, device: str | None) -> dict:
  return {**config, "device": {"type": device or config["device"]["type"]}}


def _compact_fit(
  aligned: Path,
  report: dict,
  rows: list[dict],
  output: Path,
  config: dict,
  guard: storage.StorageGuard,
  progress_every: int,
) -> dict:
  seed = config["experiment"]["seed"]
  fit_root = output / "fit"
  complete = fit_root / "index.json"
  if complete.is_file():
    result = _read(complete)
    if result.get("alignment_identity") != report["identity"]:
      raise ValueError("Existing fit belongs to a different compact alignment")
    for level, targets in result["probes"].items():
      for name, probe in targets.items():
        if (
          "predictions_sha256" in probe
          and file_sha256(fit_root / level / name / "predictions.npz")
          != probe["predictions_sha256"]
        ):
          raise ValueError(f"Altered compact probe predictions: {level}/{name}")
    return result
  bank = matrices.packed_size(report, store_random=False)
  guard.refresh()
  persistent = guard.used
  guard.admit(bank, "reserving temporary fit matrices")
  started = perf_counter()

  def on_progress(path: Path, position: int) -> None:
    if position % progress_every == 0:
      current = storage.allocated(path)
      guard.observe(persistent + current)
      guard.admit(max(0, bank - current), "packing temporary fit matrices")
      guard.progress(
        completed=position,
        total=len(rows),
        started=started,
        resumed=0,
        projected=persistent,
        phase="pack",
      )

  try:
    # Only this invocation's temporary matrices are removed on exit.
    with TemporaryDirectory(prefix=".probe-fit-", dir=output) as tmp:
      matrix_root = Path(tmp) / "matrices"
      matrices.pack(
        aligned,
        rows,
        matrix_root,
        seed=seed,
        store_random=False,
        on_progress=on_progress,
      )
      guard.refresh()
      guard.progress(
        completed=len(rows),
        total=len(rows),
        started=started,
        resumed=0,
        projected=persistent,
        phase="pack",
      )
      guard.admit(0, "starting CPU probe fitting")
      result = run_sharded(matrix_root, fit_root, rows, config, guard=guard)
      result["alignment_identity"] = report["identity"]
  finally:
    guard.refresh()
  return result


def _gpu_memory(device: str | None) -> dict | None:
  torch = sys.modules.get("torch")
  if (
    torch is None
    or not device
    or not device.startswith("cuda")
    or not torch.cuda.is_initialized()
  ):
    return None
  return {
    "device": device,
    "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
    "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
  }


def run(
  config_path: Path,
  recipe_path: Path | None,
  output: Path,
  *,
  stage: str = "all",
  device: str | None = None,
  pilot_recordings: int | None = None,
  pilot_clips_per_recording: int | None = None,
  language_disjoint: bool = False,
  error_alignments: Path | None = None,
  context_results: Path | None = None,
  compact: bool = False,
  reuse_corpus: Path | None = None,
  retain_logits: bool = False,
  acoustic_cache: Path | None = None,
  max_storage_gib: float | None = None,
  min_free_gib: float | None = None,
  progress_every: int = 200,
  measure: bool = False,
  resume: bool = False,
) -> dict:
  started = perf_counter()
  if (
    stage not in (*STAGES, "all")
    or pilot_recordings is not None
    and pilot_recordings < 1
    or pilot_clips_per_recording is not None
    and (pilot_recordings is None or pilot_clips_per_recording < 1)
  ):
    raise ValueError("Unsupported stage or pilot recording count")
  config = load_toml(config_path)
  _check_settings(config)
  if (recipe_path is None) == (reuse_corpus is None) or progress_every < 1:
    raise ValueError(
      "Supply one of --corpus or --reuse-corpus and a positive progress interval"
    )
  if not compact and any(
    (
      retain_logits,
      acoustic_cache is not None,
      max_storage_gib is not None,
      min_free_gib is not None,
    )
  ):
    raise ValueError(
      "Storage limits, acoustic cache reuse and optional logits select compact mode"
    )
  sources = []
  if recipe_path is not None:
    sources = corpus.resolve_sources(
      _expand_sources(load_toml(recipe_path)), recipe_path.resolve().parent
    )
  else:
    reuse_corpus = reuse_corpus.resolve()
    if output.resolve() == reuse_corpus or any(
      (pilot_recordings, pilot_clips_per_recording, language_disjoint)
    ):
      raise ValueError(
        "A reused corpus needs a separate output and uses its recorded membership"
      )
  layers = config["extraction"]["layers"]
  seed = config["experiment"]["seed"]
  identity = {
    "protocol": SCHEMA,
    "config_sha256": file_sha256(config_path),
    "recipe_sha256": file_sha256(recipe_path) if recipe_path else None,
    "source_files": [source["input_sha256"] for source in sources],
    "pilot_recordings": pilot_recordings,
    "pilot_clips_per_recording": pilot_clips_per_recording,
    "language_disjoint": language_disjoint,
    "mode": "compact" if compact else "reference",
    "reused_corpus": {
      "path": str(reuse_corpus),
      "report_sha256": file_sha256(reuse_corpus / "corpus_report.json"),
    }
    if reuse_corpus
    else None,
    "retain_logits": retain_logits,
    "acoustic_index_sha256": file_sha256(acoustic_cache) if acoustic_cache else None,
    "pinned_model": {"id": MODEL_ID, "revision": MODEL_REVISION},
    "implementation_sha256": {
      str(path.relative_to(Path(__file__).resolve().parents[1])): file_sha256(path)
      for path in sorted(Path(__file__).resolve().parent.glob("*.py"))
    },
  }
  output = output.resolve()
  output.mkdir(parents=True, exist_ok=True)
  with (output / ".lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    guard = storage.StorageGuard(output, max_storage_gib, min_free_gib)
    guard.admit(0, "starting the probe workflow")
    identity_path = output / "identity.json"
    if identity_path.exists():
      if _read(identity_path) != identity:
        raise ValueError(
          "Output directory belongs to a different probe recipe, config or cohort"
        )
    elif resume:
      raise ValueError("No existing probe run to resume")
    elif any(path.name != ".lock" for path in output.iterdir()):
      raise ValueError("Use a new output directory for representation probing")
    elif stage not in {"build", "all"} and reuse_corpus is None:
      raise ValueError("Build the probe corpus first")
    else:
      guard.admit(
        len(json.dumps(identity).encode()) * 2 + 8192, "publishing run identity"
      )
      atomic_write_json(identity_path, identity)
      guard.committed(identity_path)
    stages = STAGES if stage == "all" else (stage,)
    corpus_root = reuse_corpus or output
    manifest, annotations = (
      corpus_root / "corpus.jsonl",
      corpus_root / "annotations.jsonl",
    )
    receipt = corpus_root / "corpus_report.json"
    if reuse_corpus is None and "build" in stages and not receipt.exists():
      records, rows, coverage = corpus.build(
        sources,
        config["splits"],
        seed=seed,
        language_disjoint=language_disjoint,
        pilot_recordings=pilot_recordings,
        pilot_clips_per_recording=pilot_clips_per_recording,
      )
      if compact:
        bound = sum(
          len(json.dumps(r.to_dict(), ensure_ascii=False).encode()) + 1 for r in records
        )
        bound += sum(
          len(json.dumps(row, ensure_ascii=False).encode()) + 1 for row in rows
        )
        guard.admit(bound + 32768, "publishing derived corpus")
      guard.refresh()
      write_manifest(records, manifest)
      write_rows(annotations, rows)
      atomic_write_json(
        receipt,
        {
          **coverage,
          "manifest_sha256": file_sha256(manifest),
          "annotations_sha256": file_sha256(annotations),
        },
      )
    coverage = _read(receipt)
    manifest_hash = file_sha256(manifest)
    if (coverage["manifest_sha256"], coverage["annotations_sha256"]) != (
      manifest_hash,
      file_sha256(annotations),
    ):
      raise ValueError("Probe corpus changed after publication")
    records = load_manifest(manifest, validate_paths=False)
    rows = list(read_rows(annotations).values())
    if [r.utt_id for r in records] != [row["utt_id"] for row in rows]:
      raise ValueError("Probe corpus manifest and annotations disagree")
    result = coverage
    estimate = output / "storage_estimate.json"
    if "estimate" in stages or "extract" in stages or compact and "align" in stages:
      result = {
        **storage.estimate(
          records, rows, config, compact=compact, retain_logits=retain_logits
        ),
        "manifest_sha256": manifest_hash,
        "available_filesystem_bytes": shutil.disk_usage(output).free,
      }
      storage.publish_json(estimate, result, guard if compact else None)
      print(json.dumps(result), flush=True)
    rep_root, acoustic_root = output / "representations", output / "acoustics"
    rep_index, acoustic_index = (
      rep_root / "representations.index.json",
      acoustic_root / "features.index.json",
    )
    if not compact and ("extract" in stages or "align" in stages):
      # Recheck the physical audio files even on cache hits.
      for record in records:
        if file_sha256(record.audio_path) != record.audio_sha256:
          raise ValueError(f"{record.utt_id}: corpus audio fingerprint mismatch")
    gpu_device = None
    if not compact and "extract" in stages:
      if not rep_index.exists():
        model_config = _model_config(config, device)
        configure_caches(model_config)
        result = extraction.extract_manifest(
          manifest,
          rep_root,
          model_config,
          layers=tuple(layers),
          verify_logits_examples=config["extraction"]["verify_logits_examples"],
          verify_checkpoint=True,
        )
        gpu_device = result["model"].get("device")
      if not acoustic_index.exists():
        acoustic_features.extract_manifest(
          manifest,
          acoustic_root,
          acoustic_features.AcousticConfig(**config.get("acoustic", {})),
          verify_audio=True,
        )
    alignment_root = output / "aligned"
    aligned = alignment_root / "aligned.index.json"
    if compact and ("extract" in stages or "align" in stages):
      estimated_predictions = result["estimated_prediction_bytes"]
      result = fused.align_manifest(
        records,
        rows,
        alignment_root,
        _model_config(config, device),
        manifest_sha=manifest_hash,
        annotation_sha=coverage["annotations_sha256"],
        run_identity=sha256_json(identity),
        guard=guard,
        retain_logits=retain_logits,
        acoustic_index=acoustic_cache,
        progress_every=progress_every,
        estimated_predictions=estimated_predictions,
      )
      gpu_device = _read(alignment_root / "compact_identity.json")["model"].get(
        "device"
      )
    elif "align" in stages:
      if any(
        _read(path)["manifest_sha256"] != manifest_hash
        for path in (rep_index, acoustic_index)
      ):
        raise ValueError("Extraction index belongs to a different corpus")
      result = alignment.align_shards(
        rows,
        rep_index,
        acoustic_index,
        alignment_root,
        layers,
        config["alignment"],
        seed=seed,
      )
    matrix_root, fit_root = output / "matrices", output / "fit"
    fit_report = fit_root / "index.json"
    if "fit" in stages:
      if compact:
        check = fused.validate_index(
          alignment_root,
          manifest_sha=manifest_hash,
          annotation_sha=coverage["annotations_sha256"],
        )
        result = _compact_fit(
          aligned, check, rows, output, config, guard, progress_every
        )
      else:
        _read(aligned)
        matrices.pack(aligned, rows, matrix_root, seed=seed)
        result = run_sharded(matrix_root, fit_root, rows, config)
      storage.publish_json(fit_report, result, guard if compact else None)
    if "report" in stages:
      fit, alignment_report = _read(fit_report), _read(aligned)
      if compact:
        fused.validate_index(
          alignment_root,
          manifest_sha=manifest_hash,
          annotation_sha=coverage["annotations_sha256"],
        )
        if fit.get("alignment_identity") != alignment_report["identity"]:
          raise ValueError("Fit and compact alignment identities disagree")
        guard.refresh()
      root = output / "reports"
      error_report_path = root / "phone_errors.json"
      errors = (
        reporting.join_errors(
          rows,
          alignment_report,
          fit,
          fit_root,
          root,
          errors=error_alignments,
          contexts=context_results,
          minimum=config["errors"]["min_stratum_phones"],
          guard=guard if compact else None,
        )
        if error_alignments or context_results
        else _read(error_report_path)
        if error_report_path.exists()
        else {"status": "phone_error_artifacts_not_supplied"}
      )
      storage.publish_json(error_report_path, errors, guard if compact else None)
      reporting.publish(
        fit, coverage, alignment_report, errors, root, guard=guard if compact else None
      )
      result = {
        "report": str(root / "report.json"),
        "run_identity": sha256_json(identity),
      }
    if measure:
      guard.refresh()
      measurement = storage.resources(
        output, started, guard.peak, _gpu_memory(gpu_device)
      )
      guard.admit(8192, "publishing resource measurement")
      atomic_write_json(output / f"resources-{stage}.json", measurement)
      result = {**result, "resources": measurement}
    return result


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("stage", choices=(*STAGES, "all"))
  parser.add_argument("--config", type=Path, default=Path("configs/phase2/probes.toml"))
  parser.add_argument(
    "--corpus",
    type=Path,
    help="TOML recipe with archived DoReCo sources",
  )
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--device", choices=("cpu", "cuda", "auto"))
  parser.add_argument(
    "--pilot-recordings",
    type=int,
    help="Maximum recordings per partition after isolation",
  )
  parser.add_argument("--language-disjoint", action="store_true")
  parser.add_argument("--pilot-clips-per-recording", type=int)
  parser.add_argument("--error-alignments", type=Path)
  parser.add_argument("--context-results", type=Path)
  parser.add_argument("--compact", action="store_true")
  parser.add_argument("--reuse-corpus", type=Path)
  parser.add_argument("--retain-logits", action="store_true")
  parser.add_argument(
    "--acoustic-cache", type=Path, help="Read-only checksummed features.index.json"
  )
  parser.add_argument("--max-storage-gib", type=float)
  parser.add_argument("--min-free-gib", type=float)
  parser.add_argument("--progress-every", type=int, default=200, metavar="CLIPS")
  parser.add_argument("--measure", action="store_true")
  parser.add_argument("--resume", action="store_true")
  args = parser.parse_args()
  try:
    result = run(
      args.config,
      args.corpus,
      args.output,
      stage=args.stage,
      device=args.device,
      pilot_recordings=args.pilot_recordings,
      pilot_clips_per_recording=args.pilot_clips_per_recording,
      language_disjoint=args.language_disjoint,
      error_alignments=args.error_alignments,
      context_results=args.context_results,
      compact=args.compact,
      reuse_corpus=args.reuse_corpus,
      retain_logits=args.retain_logits,
      acoustic_cache=args.acoustic_cache,
      max_storage_gib=args.max_storage_gib,
      min_free_gib=args.min_free_gib,
      progress_every=args.progress_every,
      measure=args.measure,
      resume=args.resume,
    )
  except storage.StorageLimitError as exc:
    print(json.dumps({"event": "storage_limit", "error": str(exc)}), file=sys.stderr)
    raise SystemExit(2) from None
  print(
    json.dumps(
      {k: v for k, v in result.items() if k not in {"index", "probes"}}, indent=2
    )
  )


if __name__ == "__main__":
  main()
