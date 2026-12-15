"""Configurable, locked, resumable Phase 2 diagnostics workflow runner."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from src.artifacts import atomic_write_json, sha256_json
from src.config import file_sha256, load_toml


class WorkflowError(RuntimeError):
  pass


def _format(values: list[str], context: dict[str, str]) -> list[str]:
  try:
    return [value.format_map(context) for value in values]
  except KeyError as exc:
    raise WorkflowError(f"Missing workflow variable {exc.args[0]!r}") from exc


def _mode_args(stage: dict[str, Any], mode: str, context: dict[str, str]) -> list[str]:
  key = "smoke_args" if mode == "smoke" else f"{mode}_args"
  return _format(list(stage.get(key, [])), context)


def plan_workflow(
  config: dict[str, Any],
  selected: list[str] | None,
  context: dict[str, str],
  *,
  smoke: bool = False,
  mode: str | None = None,
) -> list[dict[str, Any]]:
  mode = mode or ("smoke" if smoke else "full")
  if mode not in {"smoke", "pilot", "full"}:
    raise WorkflowError(f"Unknown workflow mode {mode!r}")
  stages = config.get("stages", {})
  names = selected or list(stages)
  unknown = sorted(set(names) - stages.keys())
  if unknown:
    raise WorkflowError(f"Unknown workflow stages: {unknown}")
  plan = []
  for name in names:
    stage = stages[name]
    command = _format(list(stage["command"]), context)
    command.extend(_mode_args(stage, mode, context))
    plan.append(
      {
        "name": name,
        "dependencies": list(stage.get("dependencies", [])),
        "command": command,
        "outputs": _format(list(stage.get("outputs", [])), context),
        "inputs": _format(list(stage.get("inputs", [])), context),
        "optional": bool(stage.get("optional", False)),
        "estimated_storage_bytes": stage.get("estimated_storage_bytes"),
        "estimated_gpu_hours": stage.get("estimated_gpu_hours"),
      }
    )
  return plan


def _validate_output(path: str | Path) -> bool:
  source = Path(path)
  if not source.is_file() or source.stat().st_size == 0:
    return False
  try:
    if source.suffix == ".json":
      value = json.loads(source.read_text(encoding="utf-8"))
      if value in ({}, []):
        return False
    elif source.suffix == ".jsonl":
      rows = [line for line in source.read_text(encoding="utf-8").splitlines() if line]
      if not rows:
        return False
      for line in rows:
        json.loads(line)
  except (OSError, UnicodeError, json.JSONDecodeError):
    return False
  return True


def _input_identity(paths: list[str]) -> list[dict[str, Any]]:
  identities = []
  for value in paths:
    path = Path(value)
    if not path.is_file():
      identities.append({"path": value, "exists": False})
    else:
      identities.append(
        {
          "path": value,
          "exists": True,
          "size_bytes": path.stat().st_size,
          "sha256": file_sha256(path),
        }
      )
  return identities


@contextlib.contextmanager
def _exclusive_lock(path: Path):
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("a+", encoding="utf-8") as handle:
    try:
      fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
      raise WorkflowError(f"Another diagnostics workflow holds {path}") from exc
    handle.seek(0)
    handle.truncate()
    handle.write(f"pid={os.getpid()} started={time.time()}\n")
    handle.flush()
    try:
      yield
    finally:
      fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _storage_check(root: Path, stage: dict[str, Any], budget: int | None) -> None:
  estimate = stage.get("estimated_storage_bytes")
  if estimate is None:
    return
  estimate = int(estimate)
  used = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
  if budget is not None and used + estimate > budget:
    raise WorkflowError(
      f"{stage['name']}: used plus estimated storage {used + estimate} "
      f"exceeds budget {budget}"
    )
  free = shutil.disk_usage(root).free
  if estimate > free:
    raise WorkflowError(
      f"{stage['name']}: estimated storage {estimate} exceeds free bytes {free}"
    )


def _progress(path: Path, stage: str, status: str, **details: Any) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("a", encoding="utf-8") as handle:
    handle.write(
      json.dumps(
        {"time_unix": time.time(), "stage": stage, "status": status, **details},
        ensure_ascii=False,
      )
      + "\n"
    )
    handle.flush()
    os.fsync(handle.fileno())


def _run_stage(command: list[str], log_path: Path) -> int:
  """Stream combined output so long Bascom stages remain observable."""
  log_path.parent.mkdir(parents=True, exist_ok=True)
  with log_path.open("w", encoding="utf-8") as log:
    process = subprocess.Popen(
      [sys.executable, *command],
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      text=True,
      bufsize=1,
    )
    try:
      assert process.stdout is not None
      for line in process.stdout:
        log.write(line)
        log.flush()
      return process.wait()
    except BaseException:
      process.terminate()
      try:
        process.wait(timeout=10)
      except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
      raise


def run_workflow(
  config_path: str | Path,
  *,
  selected: list[str] | None = None,
  context: dict[str, str] | None = None,
  dry_run: bool = False,
  resume: bool = False,
  smoke: bool = False,
  mode: str | None = None,
  device: str | None = None,
  storage_budget_bytes: int | None = None,
) -> dict[str, Any]:
  config_path = Path(config_path)
  config = load_toml(config_path)
  mode = mode or ("smoke" if smoke else "full")
  variables = {key: str(value) for key, value in config.get("variables", {}).items()}
  variables.update(context or {})
  variables["mode"] = mode
  if device is not None:
    variables["device"] = device
    device_config = config.get("device_configs", {}).get(device)
    if device_config is not None:
      variables["baseline_config"] = str(device_config)
  root_template = variables.get("output_root", "experiments/phase2/{mode}")
  root = Path(root_template.format_map(variables))
  variables["output_root"] = str(root)
  root.mkdir(parents=True, exist_ok=True)
  state_path = root / "workflow_state.json"
  state = (
    json.loads(state_path.read_text(encoding="utf-8"))
    if state_path.is_file()
    else {"schema": "phase2-diagnostics-workflow-v2", "completed": {}}
  )
  plan = plan_workflow(config, selected, variables, mode=mode)
  names = {stage["name"] for stage in plan}
  for stage in plan:
    missing = [
      dependency
      for dependency in stage["dependencies"]
      if dependency not in state["completed"] and dependency not in names
    ]
    if missing:
      raise WorkflowError(f"{stage['name']}: unmet dependencies {missing}")
  report: dict[str, Any] = {
    "schema": "phase2-diagnostics-workflow-report-v2",
    "config": str(config_path),
    "mode": mode,
    "device": variables.get("device"),
    "dry_run": dry_run,
    "resume": resume,
    "smoke": mode == "smoke",
    "output_root": str(root),
    "stages": [],
  }
  with _exclusive_lock(root / ".workflow.lock"):
    progress_path = root / "progress.jsonl"
    for stage in plan:
      name = stage["name"]
      inputs = _input_identity(stage["inputs"])
      fingerprint = sha256_json(
        {
          "workflow_config_sha256": file_sha256(config_path),
          "mode": mode,
          "device": variables.get("device"),
          "command": stage["command"],
          "outputs": stage["outputs"],
          "inputs": inputs,
        }
      )
      prior = state["completed"].get(name)
      valid_outputs = all(_validate_output(path) for path in stage["outputs"])
      output_identities = _input_identity(stage["outputs"])
      if (
        resume
        and prior
        and prior.get("fingerprint") == fingerprint
        and valid_outputs
        and prior.get("output_identities") == output_identities
      ):
        report["stages"].append(
          {**stage, "status": "resumed", "fingerprint": fingerprint}
        )
        _progress(progress_path, name, "resumed", fingerprint=fingerprint)
        continue
      if dry_run:
        report["stages"].append(
          {
            **stage,
            "status": "planned",
            "fingerprint": fingerprint,
            "input_identities": inputs,
          }
        )
        _progress(progress_path, name, "planned", fingerprint=fingerprint)
        continue
      try:
        _storage_check(root, stage, storage_budget_bytes)
        blocked_dependencies = [
          dependency
          for dependency in stage["dependencies"]
          if state["completed"].get(dependency, {}).get("status") == "blocked"
        ]
        if blocked_dependencies:
          raise WorkflowError(f"blocked dependencies {blocked_dependencies}")
        started = time.time()
        log_path = root / "logs" / f"{name}.log"
        _progress(progress_path, name, "started", fingerprint=fingerprint)
        returncode = _run_stage(stage["command"], log_path)
        if returncode:
          raise WorkflowError(f"exit code {returncode}; see {log_path}")
        invalid_outputs = [
          path for path in stage["outputs"] if not _validate_output(path)
        ]
        if invalid_outputs:
          raise WorkflowError(f"missing or invalid outputs: {invalid_outputs}")
        result = {
          "fingerprint": fingerprint,
          "status": "completed",
          "completed_at_unix": time.time(),
          "elapsed_sec": time.time() - started,
          "outputs": stage["outputs"],
          "output_identities": _input_identity(stage["outputs"]),
        }
        state["completed"][name] = result
        atomic_write_json(state_path, state)
        report["stages"].append(
          {**stage, "status": "completed", "fingerprint": fingerprint}
        )
        _progress(
          progress_path,
          name,
          "completed",
          fingerprint=fingerprint,
          elapsed_sec=result["elapsed_sec"],
        )
      except (OSError, WorkflowError, KeyboardInterrupt) as exc:
        status = "blocked" if stage["optional"] else "failed"
        failure = {
          "stage": name,
          "status": status,
          "error": f"{type(exc).__name__}: {exc}",
          "command": stage["command"],
          "fingerprint": fingerprint,
        }
        atomic_write_json(root / "logs" / f"{name}.failure.json", failure)
        _progress(
          progress_path,
          name,
          status,
          fingerprint=fingerprint,
          error=failure["error"],
        )
        report["stages"].append({**stage, **failure})
        if stage["optional"]:
          state["completed"][name] = failure
          atomic_write_json(state_path, state)
          continue
        atomic_write_json(root / "failure.json", failure)
        atomic_write_json(root / "workflow_report.json", report)
        raise WorkflowError(f"Stage {name} failed: {exc}") from exc
  atomic_write_json(root / "workflow_report.json", report)
  return report


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--config", required=True)
  parser.add_argument("--stage", action="append")
  parser.add_argument("--set", action="append", default=[], dest="variables")
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("--resume", action="store_true")
  parser.add_argument("--smoke", action="store_true", help="Alias for --mode smoke")
  parser.add_argument("--mode", choices=("smoke", "pilot", "full"))
  parser.add_argument("--device", choices=("cpu", "cuda", "auto"))
  parser.add_argument("--storage-budget-bytes", type=int)
  args = parser.parse_args()
  if args.smoke and args.mode not in {None, "smoke"}:
    raise WorkflowError("--smoke cannot be combined with a non-smoke --mode")
  context = {}
  for value in args.variables:
    key, separator, item = value.partition("=")
    if not separator:
      raise WorkflowError("--set values must use KEY=VALUE")
    context[key] = item
  report = run_workflow(
    args.config,
    selected=args.stage,
    context=context,
    dry_run=args.dry_run,
    resume=args.resume,
    smoke=args.smoke,
    mode=args.mode,
    device=args.device,
    storage_budget_bytes=args.storage_budget_bytes,
  )
  print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
  main()
