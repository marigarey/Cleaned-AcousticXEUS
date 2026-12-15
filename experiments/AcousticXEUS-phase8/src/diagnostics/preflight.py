"""Verify a provisioned host before running Phase 2 diagnostics.

The command is deliberately offline: it validates local files, interpreters,
packages, CUDA, permissions, storage, and frozen dataset identities without
downloading models or data.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from packaging.specifiers import SpecifierSet
from packaging.version import Version

from src.artifacts import atomic_write_json, sha256_json
from src.config import file_sha256, load_toml
from src.datasets.manifest import audio_sha256, load_manifest


def _result(name: str, status: str, message: str, **evidence: Any) -> dict[str, Any]:
  return {"name": name, "status": status, "message": message, "evidence": evidence}


def _expand(value: str, variables: dict[str, str]) -> Path:
  try:
    expanded = os.path.expandvars(value).format_map(variables)
  except KeyError as exc:
    raise ValueError(f"unresolved variable {exc.args[0]!r} in {value!r}") from exc
  if "$" in expanded:
    raise ValueError(f"unresolved environment variable in {value!r}")
  return Path(expanded).expanduser()


def _check_current_packages(requirements: dict[str, str]) -> list[dict[str, Any]]:
  checks = []
  for package, specifier in sorted(requirements.items()):
    try:
      installed = importlib.metadata.version(package)
      matches = Version(installed) in SpecifierSet(str(specifier))
      checks.append(
        _result(
          f"package:{package}",
          "passed" if matches else "blocked",
          f"installed {installed}; required {specifier}",
          installed=installed,
          required=specifier,
        )
      )
    except importlib.metadata.PackageNotFoundError:
      checks.append(
        _result(f"package:{package}", "blocked", f"not installed; required {specifier}")
      )
  return checks


def _check_environment(name: str, config: dict[str, Any], variables: dict[str, str]):
  required = bool(config.get("required", True))
  try:
    python = _expand(str(config["python"]), variables)
  except ValueError as exc:
    return _result(
      f"environment:{name}",
      "blocked" if required else "warning",
      str(exc),
      required=required,
    )
  packages = config.get("packages", {})
  if not python.is_file() or not os.access(python, os.X_OK):
    return _result(
      f"environment:{name}",
      "blocked" if required else "warning",
      f"interpreter is unavailable: {python}",
      required=required,
    )
  script = (
    "import importlib.metadata,json,sys; "
    "names=json.loads(sys.argv[1]); "
    "print(json.dumps({n:importlib.metadata.version(n) for n in names}))"
  )
  process = subprocess.run(
    [str(python), "-c", script, json.dumps(sorted(packages))],
    capture_output=True,
    text=True,
    check=False,
  )
  if process.returncode:
    return _result(
      f"environment:{name}",
      "blocked" if required else "warning",
      "interpreter/package inspection failed",
      python=str(python),
      stderr=process.stderr.strip(),
    )
  versions = json.loads(process.stdout)
  mismatches = {
    package: {"installed": versions[package], "required": specifier}
    for package, specifier in packages.items()
    if Version(versions[package]) not in SpecifierSet(str(specifier))
  }
  return _result(
    f"environment:{name}",
    ("blocked" if required else "warning") if mismatches else "passed",
    "external environment inspected",
    python=str(python),
    versions=versions,
    mismatches=mismatches,
    required=required,
  )


def _check_path(
  kind: str, name: str, config: dict[str, Any], variables: dict[str, str]
) -> dict[str, Any]:
  required = bool(config.get("required", True))
  try:
    path = _expand(str(config["path"]), variables)
  except ValueError as exc:
    return _result(
      f"{kind}:{name}",
      "blocked" if required else "warning",
      str(exc),
      required=required,
    )
  exists = path.is_file() if kind in {"checkpoint", "dataset"} else path.exists()
  status = "passed" if exists else ("blocked" if required else "warning")
  evidence: dict[str, Any] = {"path": str(path), "required": required}
  if not exists:
    return _result(f"{kind}:{name}", status, "path is unavailable", **evidence)
  if path.is_file():
    evidence.update(size_bytes=path.stat().st_size, sha256=file_sha256(path))
    expected = config.get("sha256")
    if expected and evidence["sha256"] != expected:
      return _result(
        f"{kind}:{name}", "blocked", "SHA-256 identity mismatch", **evidence
      )
  if kind == "dataset":
    try:
      records = load_manifest(
        path, validate_paths=bool(config.get("validate_audio", True))
      )
      evidence["utterances"] = len(records)
      expected_count = config.get("utterances")
      if expected_count is not None and len(records) != int(expected_count):
        return _result(
          f"{kind}:{name}", "blocked", "manifest membership count mismatch", **evidence
        )
      evidence["membership_sha256"] = file_sha256(path)
      if bool(config.get("validate_audio", True)):
        audio_identities = []
        mismatches = []
        missing_declared_hashes = 0
        for record in records:
          audio_path = Path(record.audio_path).expanduser()
          if not audio_path.is_absolute():
            audio_path = path.parent / audio_path
          actual = audio_sha256(audio_path)
          if record.audio_sha256 is None:
            missing_declared_hashes += 1
          elif record.audio_sha256 != actual:
            mismatches.append(record.utt_id)
          audio_identities.append(
            {
              "utt_id": record.utt_id,
              "audio_sha256": actual,
              "clip_start_sec": record.clip_start_sec,
              "clip_end_sec": record.clip_end_sec,
              "reference_ipa": record.reference_ipa,
            }
          )
        evidence["audio_membership_sha256"] = sha256_json(audio_identities)
        evidence["missing_declared_audio_hashes"] = missing_declared_hashes
        if mismatches:
          evidence["audio_hash_mismatch_ids"] = mismatches[:10]
          return _result(
            f"{kind}:{name}",
            "blocked",
            "manifest-declared audio identities do not match actual files",
            **evidence,
          )
    except Exception as exc:
      return _result(
        f"{kind}:{name}",
        "blocked",
        f"manifest validation failed: {type(exc).__name__}: {exc}",
        **evidence,
      )
  return _result(f"{kind}:{name}", "passed", "identity verified", **evidence)


def _check_writable(name: str, value: str, variables: dict[str, str]):
  try:
    path = _expand(value, variables)
    path.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path, prefix=".preflight-", delete=True):
      pass
    return _result(
      f"writable:{name}", "passed", "write and cleanup succeeded", path=str(path)
    )
  except (OSError, ValueError) as exc:
    return _result(f"writable:{name}", "blocked", str(exc), path=value)


def _cuda_check(requested: bool, minimum_free_bytes: int) -> dict[str, Any]:
  try:
    import torch

    available = torch.cuda.is_available()
    evidence: dict[str, Any] = {
      "torch_version": torch.__version__,
      "torch_cuda_version": torch.version.cuda,
      "available": available,
    }
    if not available:
      return _result(
        "cuda",
        "blocked" if requested else "warning",
        "torch.cuda.is_available() is false",
        **evidence,
      )
    devices = []
    enough = False
    for index in range(torch.cuda.device_count()):
      free, total = torch.cuda.mem_get_info(index)
      devices.append(
        {
          "index": index,
          "name": torch.cuda.get_device_name(index),
          "capability": list(torch.cuda.get_device_capability(index)),
          "free_bytes": free,
          "total_bytes": total,
        }
      )
      enough |= free >= minimum_free_bytes
    evidence["devices"] = devices
    return _result(
      "cuda",
      "passed" if enough else "blocked",
      "CUDA runtime and free memory checked",
      **evidence,
    )
  except Exception as exc:
    return _result(
      "cuda",
      "blocked" if requested else "warning",
      f"CUDA inspection failed: {type(exc).__name__}: {exc}",
    )


def run_preflight(config_path: str | Path) -> dict[str, Any]:
  config = load_toml(config_path)
  variables = {
    **{key: str(value) for key, value in config.get("variables", {}).items()},
    **os.environ,
  }
  checks: list[dict[str, Any]] = []
  checks.extend(_check_current_packages(config.get("packages", {})))
  for name, environment in config.get("environments", {}).items():
    checks.append(_check_environment(name, environment, variables))
  for kind in ("checkpoint", "dataset"):
    for name, item in config.get(f"{kind}s", {}).items():
      checks.append(_check_path(kind, name, item, variables))
  for name, item in config.get("writable", {}).items():
    value = item.get("path") if isinstance(item, dict) else item
    checks.append(_check_writable(name, str(value), variables))
  resources = config.get("resources", {})
  required_free = int(resources.get("minimum_free_bytes", 0))
  try:
    storage_path = _expand(str(resources.get("storage_path", ".")), variables)
    usage = shutil.disk_usage(storage_path)
    checks.append(
      _result(
        "storage",
        "passed" if usage.free >= required_free else "blocked",
        "available storage checked",
        path=str(storage_path),
        free_bytes=usage.free,
        total_bytes=usage.total,
        minimum_free_bytes=required_free,
      )
    )
  except (OSError, ValueError) as exc:
    checks.append(
      _result("storage", "blocked", str(exc), path=resources.get("storage_path", "."))
    )
  checks.append(
    _cuda_check(
      bool(resources.get("require_cuda", False)),
      int(resources.get("minimum_cuda_free_bytes", 0)),
    )
  )
  counts = {
    status: sum(check["status"] == status for check in checks)
    for status in ("passed", "warning", "blocked")
  }
  return {
    "schema": "phase2-preflight-v1",
    "config_path": str(config_path),
    "config_sha256": file_sha256(config_path),
    "offline": True,
    "status": "blocked" if counts["blocked"] else "passed",
    "counts": counts,
    "checks": checks,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", required=True)
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  report = run_preflight(args.config)
  atomic_write_json(args.output, report)
  print(json.dumps(report, indent=2, sort_keys=True))
  if report["status"] == "blocked":
    raise SystemExit(2)


if __name__ == "__main__":
  main()
