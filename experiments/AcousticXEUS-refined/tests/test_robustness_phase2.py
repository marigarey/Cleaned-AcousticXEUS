import numpy as np

from src.diagnostics.figures import robustness_curve
from src.robustness.perturbations import perturb


def test_perturbations_are_deterministic_and_policy_is_explicit() -> None:
  samples = np.linspace(-0.1, 0.1, 1600, dtype=np.float32)
  first = perturb(samples, 16_000, "noise", 10, seed=7)
  second = perturb(samples, 16_000, "noise", 10, seed=7)
  np.testing.assert_array_equal(first.samples, second.samples)
  assert first.reference_policy == "reference_preserving_candidate"
  sensitivity = perturb(samples, 16_000, "formant", 1.1, seed=7)
  assert sensitivity.reference_policy == "phonetic_sensitivity"


def test_robustness_figure_exports_svg_and_png(tmp_path) -> None:
  report = {
    "conditions": [
      {
        "condition": "gain",
        "strength": -6,
        "perturbed": {"micro": {"per": 10.0}},
      },
      {
        "condition": "gain",
        "strength": 6,
        "perturbed": {"micro": {"per": 12.0}},
      },
    ]
  }
  robustness_curve(report, tmp_path / "curve")
  assert (tmp_path / "curve.svg").is_file()
  assert (tmp_path / "curve.png").is_file()
