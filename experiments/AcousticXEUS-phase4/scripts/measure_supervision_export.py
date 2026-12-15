"""Measure exporter wall time and sampled process-tree RSS from AcousticXEUS."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import psutil


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--examples", type=int, required=True)
  parser.add_argument(
    "--baseline-ref", help="Replace @exporter@ with the exporter at this Git revision"
  )
  parser.add_argument("command", nargs=argparse.REMAINDER)
  args = parser.parse_args()
  command = args.command[1:] if args.command[:1] == ["--"] else args.command
  if not command or args.examples < 1:
    parser.error("Supply a command and a positive example count")
  if args.baseline_ref is not None:
    repo = Path(__file__).resolve().parents[1]
    if command.count("@exporter@") != 1:
      parser.error("A baseline invocation requires exactly one @exporter@ argument")
    baseline = subprocess.check_output(
      ["git", "show", f"{args.baseline_ref}:scripts/export_wav2ipa_supervision.py"],
      cwd=repo,
    )
    with TemporaryDirectory() as temporary:
      script = Path(temporary) / "export_wav2ipa_supervision.py"
      script.write_bytes(baseline)
      command[command.index("@exporter@")] = str(script)
      measure(command, args.examples)
  else:
    measure(command, args.examples)


def measure(command: list[str], examples: int) -> None:
  started = perf_counter()
  with subprocess.Popen(command) as process:
    root = psutil.Process(process.pid)
    peak = 0
    while process.poll() is None:
      try:
        family = [root, *root.children(recursive=True)]
      except psutil.Error:
        family = []
      total = 0
      for member in family:
        try:
          total += member.memory_info().rss
        except psutil.Error:
          continue
      peak = max(total, peak)
      sleep(0.025)
    elapsed = perf_counter() - started
    print(
      json.dumps(
        {
          "example_count": examples,
          "wall_sec": elapsed,
          "examples_per_sec": examples / elapsed if process.returncode == 0 else None,
          "sampled_peak_tree_rss_mib": peak / 2**20,
          "exit_code": process.returncode,
        }
      )
    )
    if process.returncode:
      raise SystemExit(process.returncode)


if __name__ == "__main__":
  main()
