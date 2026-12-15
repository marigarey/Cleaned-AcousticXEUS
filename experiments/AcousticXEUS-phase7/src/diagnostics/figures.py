"""Publication-oriented SVG/PNG figures backed by machine-readable rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def robustness_curve(report: dict, output: str | Path) -> None:
  import matplotlib.pyplot as plt

  groups = {}
  for row in report["conditions"]:
    groups.setdefault(row["condition"], []).append(row)
  figure, axis = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
  for name, rows in sorted(groups.items()):
    rows.sort(key=lambda row: row["strength"])
    axis.plot(
      [row["strength"] for row in rows],
      [row["perturbed"]["micro"]["per"] for row in rows],
      marker="o",
      label=name,
    )
  axis.set(xlabel="Perturbation strength", ylabel="Micro PER (%)")
  axis.grid(alpha=0.25)
  axis.legend(frameon=False)
  destination = Path(output)
  destination.parent.mkdir(parents=True, exist_ok=True)
  figure.savefig(destination.with_suffix(".svg"))
  figure.savefig(destination.with_suffix(".png"), dpi=300)
  plt.close(figure)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--robustness-report", required=True)
  parser.add_argument("--output", required=True, help="Output basename")
  args = parser.parse_args()
  report = json.loads(Path(args.robustness_report).read_text(encoding="utf-8"))
  robustness_curve(report, args.output)


if __name__ == "__main__":
  main()
