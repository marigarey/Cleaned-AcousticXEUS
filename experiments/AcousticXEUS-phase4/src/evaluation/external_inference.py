"""Run an external recognizer in its own Python environment.

Adapters are command templates rather than imports so incompatible Allosaurus or
wav2ipa dependency stacks never enter the locked AcousticXEUS environment.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from src.artifacts import atomic_write_json, atomic_write_text, sha256_json
from src.config import file_sha256, load_toml
from src.datasets.manifest import audio_sha256, load_manifest
from src.evaluation.ipa import segment_phones


def _command(values: list[str], context: dict[str, str]) -> list[str]:
  try:
    return [value.format_map(context) for value in values]
  except KeyError as exc:
    raise ValueError(f"Unknown adapter command placeholder {exc.args[0]!r}") from exc


def _parse_output(stdout: str, output_format: str) -> tuple[str, list[str]]:
  raw = stdout.strip()
  if output_format == "json":
    value = json.loads(raw)
    if not isinstance(value, dict):
      raise ValueError("JSON adapter output must be an object")
    tokens = value.get("prediction_phones")
    normalized = value.get("prediction_ipa")
    if tokens is None and isinstance(normalized, str):
      tokens = segment_phones(normalized)
    if not isinstance(tokens, list) or not all(
      isinstance(token, str) and token and not any(char.isspace() for char in token)
      for token in tokens
    ):
      raise ValueError("JSON adapter output requires explicit prediction_phones")
    return str(value.get("raw_prediction", normalized or " ".join(tokens))), tokens
  if output_format == "space_tokens":
    tokens = raw.split() if raw else []
    return raw, tokens
  raise ValueError(f"Unknown adapter output format {output_format!r}")


def _checkpoint_sha256(path: Path | None) -> str | None:
  if path is None:
    return None
  if path.is_file():
    return file_sha256(path)
  files = sorted(item for item in path.rglob("*") if item.is_file())
  if not files:
    raise ValueError(f"Checkpoint directory contains no files: {path}")
  return sha256_json(
    [
      {
        "relative_path": str(item.relative_to(path)),
        "size_bytes": item.stat().st_size,
        "sha256": file_sha256(item),
      }
      for item in files
    ]
  )


def run_external(
  manifest: str | Path,
  adapter_config: str | Path,
  adapter_name: str,
  *,
  limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
  config = load_toml(adapter_config)
  try:
    adapter = config["adapters"][adapter_name]
  except KeyError as exc:
    raise ValueError(f"Unknown external adapter {adapter_name!r}") from exc
  python = Path(str(adapter["python"])).expanduser()
  checkpoint_value = str(adapter.get("checkpoint", ""))
  checkpoint = Path(checkpoint_value).expanduser() if checkpoint_value else None
  blockers = []
  if not python.is_file():
    blockers.append(f"Python interpreter unavailable: {python}")
  if checkpoint is not None and not checkpoint.exists():
    blockers.append(f"Checkpoint unavailable: {checkpoint}")
  if blockers:
    return [], {
      "schema": "phase2-external-inference-v1",
      "model": adapter_name,
      "status": "blocked",
      "blockers": blockers,
      "synthetic_results_generated": False,
    }
  checkpoint_identity = _checkpoint_sha256(checkpoint)
  records = load_manifest(manifest)
  if limit is not None:
    records = records[:limit]
  rows = []
  failures = 0
  for record in records:
    audio = Path(record.audio_path).expanduser()
    if not audio.is_absolute():
      audio = Path(manifest).parent / audio
    actual_hash = audio_sha256(audio)
    if record.audio_sha256 is not None and actual_hash != record.audio_sha256:
      raise ValueError(f"{record.utt_id}: manifest audio SHA-256 mismatch")
    context = {
      "python": str(python),
      "audio": str(audio),
      "checkpoint": str(checkpoint or ""),
      "utt_id": record.utt_id,
    }
    command = _command(list(adapter["command"]), context)
    started = time.perf_counter()
    error = None
    raw, tokens = "", []
    try:
      process = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        timeout=float(adapter.get("timeout_sec", 600)),
      )
    except (OSError, subprocess.TimeoutExpired) as exc:
      error = f"{type(exc).__name__}: {exc}"
      failures += 1
    else:
      if process.returncode:
        error = f"exit {process.returncode}: {process.stderr.strip()}"
        failures += 1
      else:
        try:
          raw, tokens = _parse_output(
            process.stdout, str(adapter.get("output_format", "space_tokens"))
          )
        except Exception as exc:
          error = f"{type(exc).__name__}: {exc}"
          failures += 1
    latency = time.perf_counter() - started
    rows.append(
      {
        "utt_id": record.utt_id,
        "model": adapter_name,
        "model_revision": adapter.get("model_revision"),
        "checkpoint": str(checkpoint) if checkpoint else None,
        "checkpoint_sha256": checkpoint_identity,
        "audio_sha256": actual_hash,
        "raw_prediction": raw,
        "prediction_phones": tokens,
        "prediction_ipa": " ".join(tokens),
        "inference_error": error,
        "inference_latency_sec": latency,
        "decoding_config": adapter.get("decoding", {}),
      }
    )
  return rows, {
    "schema": "phase2-external-inference-v1",
    "model": adapter_name,
    "status": "completed",
    "manifest": str(manifest),
    "manifest_sha256": file_sha256(manifest),
    "adapter_config_sha256": file_sha256(adapter_config),
    "checkpoint_sha256": checkpoint_identity,
    "utterances": len(rows),
    "failures": failures,
    "synthetic_results_generated": False,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--manifest", required=True)
  parser.add_argument("--adapter-config", required=True)
  parser.add_argument("--adapter", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--limit", type=int)
  args = parser.parse_args()
  rows, report = run_external(
    args.manifest, args.adapter_config, args.adapter, limit=args.limit
  )
  output = Path(args.output)
  output.mkdir(parents=True, exist_ok=True)
  atomic_write_json(output / "status.json", report)
  if report["status"] == "blocked":
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(3)
  atomic_write_text(
    output / "predictions.jsonl",
    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
  )
  print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
  main()
