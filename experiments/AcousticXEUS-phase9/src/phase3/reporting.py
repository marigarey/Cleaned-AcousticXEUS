"""Development confidence plots backed by the structured reliability report."""

from __future__ import annotations

from io import BytesIO

from src.artifacts import atomic_write_bytes


def confidence_figure(report, path):
  from matplotlib.backends.backend_svg import FigureCanvasSVG
  from matplotlib.figure import Figure

  baseline = report["development_results"]["A0"]["cohorts"]
  selected = report["selected"]["experiment"]["experiment_id"]
  cohorts = [name for name, metrics in baseline.items() if metrics["confidence"]]
  if not cohorts:
    return False
  figure = Figure(figsize=(9, 3.6 * len(cohorts)), layout="constrained")
  FigureCanvasSVG(figure)
  axes = figure.subplots(len(cohorts), 2, squeeze=False)
  for name, (reliability, risk) in zip(cohorts, axes, strict=True):
    title = name.replace("_", " ").capitalize()
    reliability.plot([0, 1], [0, 1], linestyle="--", color="0.5")
    for run in dict.fromkeys(("A0", selected)):
      metrics = report["development_results"][run]["cohorts"][name]["confidence"]
      if not metrics:
        continue
      bins = metrics["reliability_bins"]
      reliability.plot(
        [item["confidence"] for item in bins],
        [item["accuracy"] for item in bins],
        marker="o",
        label=f"{run} (n={metrics['count']})",
      )
      points = sorted(
        (p for p in metrics["risk_coverage"] if p["risk"] is not None),
        key=lambda p: p["coverage"],
      )
      risk.plot(
        [p["coverage"] for p in points],
        [p["risk"] for p in points],
        marker=".",
        label=run,
      )
    reliability.set(
      title=f"{title} · reliability",
      xlabel="Mean phone confidence proxy",
      ylabel="Exact-match frequency",
      xlim=(0, 1),
      ylim=(0, 1),
    )
    risk.set(
      title=f"{title} · selective risk",
      xlabel="Emission coverage",
      ylabel="Error among retained emissions",
      xlim=(0, 1),
      ylim=(0, 1),
    )
    for axis in (reliability, risk):
      axis.grid(alpha=0.25)
      axis.legend(frameon=False)
  if report["synthetic"]:
    figure.suptitle("Synthetic decoder outputs")
  buffer = BytesIO()
  figure.savefig(buffer, format="svg")
  atomic_write_bytes(path, buffer.getvalue())
  return True
