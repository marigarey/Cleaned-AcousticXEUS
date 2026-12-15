"""Experiment-directory safety and runtime provenance."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import config_fingerprint


class ExperimentError(RuntimeError):
  pass


def git_commit() -> str | None:
  try:
    return subprocess.run(
      ["git", "rev-parse", "HEAD"],
      check=True,
      capture_output=True,
      text=True,
    ).stdout.strip()
  except (OSError, subprocess.CalledProcessError):
    return None


def dependency_versions() -> dict[str, str]:
  names = [
    "huggingface-hub",
    "matplotlib",
    "numpy",
    "packaging",
    "panphon",
    "praat-parselmouth",
    "psutil",
    "pyyaml",
    "scipy",
    "soundfile",
    "torch",
    "torchaudio",
    "tqdm",
    "transformers",
    "typeguard",
  ]
  result = {}
  for name in names:
    try:
      result[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
      result[name] = "not-installed"
  return result


def runtime_metadata() -> dict[str, Any]:
  return {
    "python": sys.version,
    "platform": platform.platform(),
    "machine": platform.machine(),
    "processor": platform.processor(),
    "cpu_count": os.cpu_count(),
    "git_commit": git_commit(),
    "dependencies": dependency_versions(),
  }


def prepare_experiment(
  output: str | Path,
  config: dict[str, Any],
  config_path: str | Path,
  identity: dict[str, Any],
) -> Path:
  root = Path(output)
  root.mkdir(parents=True, exist_ok=True)
  metadata_path = root / "metadata.json"
  fingerprint = config_fingerprint(config)
  if metadata_path.exists():
    current = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {"config_fingerprint": fingerprint, **identity}
    actual = {key: current.get(key) for key in expected}
    if actual != expected:
      raise ExperimentError(
        f"Refusing incompatible resume in {root}: expected {expected}, found {actual}"
      )
  else:
    metadata = {
      "config_fingerprint": fingerprint,
      **identity,
      "runtime": runtime_metadata(),
      "seed": config.get("experiment", {}).get("seed", 0),
    }
    metadata_path.write_text(
      json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
      encoding="utf-8",
    )
    (root / "resolved_config.toml").write_text(
      Path(config_path).read_text(encoding="utf-8"), encoding="utf-8"
    )
  for filename in ("predictions.jsonl", "failures.jsonl"):
    (root / filename).touch(exist_ok=True)
  for filename in ("metrics.json", "profile.json"):
    destination = root / filename
    if not destination.exists():
      destination.write_text("{}\n", encoding="utf-8")
  for filename in ("per_utterance_metrics.csv", "per_language_metrics.csv"):
    (root / filename).touch(exist_ok=True)
  return root
