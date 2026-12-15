"""TOML configuration loading, resolution, and compatibility hashing."""

from __future__ import annotations

import hashlib
import os
import tomllib
from pathlib import Path
from typing import Any

from .artifacts import canonical_json


class ConfigError(ValueError):
  pass


def load_config(path: str | Path) -> dict[str, Any]:
  config_path = Path(path)
  try:
    with config_path.open("rb") as handle:
      config = tomllib.load(handle)
  except (OSError, tomllib.TOMLDecodeError) as exc:
    raise ConfigError(f"Could not load TOML config {config_path}: {exc}") from exc
  required = {
    "model",
    "device",
    "precision",
    "dataset",
    "inference",
    "evaluation",
    "benchmark",
  }
  missing = sorted(required - config.keys())
  if missing:
    raise ConfigError(f"Config is missing required sections: {', '.join(missing)}")
  return config


def config_fingerprint(config: dict[str, Any]) -> str:
  return hashlib.sha256(canonical_json(config).encode()).hexdigest()


def file_sha256(path: str | Path) -> str:
  digest = hashlib.sha256()
  with Path(path).open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def load_toml(path: str | Path) -> dict[str, Any]:
  """Load an arbitrary Phase 2 TOML file without Phase 1 section assumptions."""
  config_path = Path(path)
  try:
    with config_path.open("rb") as handle:
      return tomllib.load(handle)
  except (OSError, tomllib.TOMLDecodeError) as exc:
    raise ConfigError(f"Could not load TOML config {config_path}: {exc}") from exc


def configure_caches(config: dict[str, Any], base: str | Path | None = None) -> Path:
  cache_root = Path(
    os.environ.get("ACOUSTICXEUS_CACHE_DIR")
    or config.get("cache", {}).get("root", ".cache/acousticxeus")
  )
  if not cache_root.is_absolute():
    cache_root = Path(base or Path.cwd()) / cache_root
  cache_root.mkdir(parents=True, exist_ok=True)
  mappings = {
    "HF_HOME": cache_root / "huggingface",
    "TORCH_HOME": cache_root / "torch",
    "XDG_CACHE_HOME": cache_root,
  }
  for name, value in mappings.items():
    value.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(name, str(value))
  return cache_root
