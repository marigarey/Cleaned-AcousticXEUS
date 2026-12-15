import unittest
import torch
from src.phase3d.adaptive import budget_weights, adapt


class AdaptiveTests(unittest.TestCase):
  def test_budget(self):
    weights = {"acoustic": .5, "acoustic_boundary": .02}
    sample = {"tasks": {"ctc": {"status": "ok", "raw_norm": 2.},
                        "acoustic": {"status": "ok", "raw_norm": 4.},
                        "acoustic_boundary": {"status": "ok", "raw_norm": 10.}}}
    w = budget_weights(weights, sample)
    self.assertAlmostEqual(w["acoustic"] * 4 + w["acoustic_boundary"] * 10, .5)
    self.assertLessEqual(w["acoustic"], weights["acoustic"])
    sample["tasks"]["ctc"]["status"] = "no_support"
    self.assertEqual(budget_weights(weights, sample), weights)

  def test_graph(self):
    model = torch.nn.Module()
    model.fusion = torch.nn.Linear(1, 1, bias=False)
    h = model.fusion(torch.ones(1, 1)).sum()
    weights = dict(acoustic=.5, acoustic_boundary=.02, boundary=0., articulatory=0.)
    losses = dict(ctc=h, acoustic=10*h, acoustic_boundary=5*h,
                  boundary=h*0, articulatory=h*0, ctc_targets=1,
                  acoustic_targets=1, acoustic_reliability_support=1,
                  acoustic_boundary_targets=1, acoustic_boundary_reliability_support=1)
    out, sample = adapt(model, losses, weights, batch_index=0, optimizer_updates=0)
    self.assertIsNone(model.fusion.weight.grad)
    out["total"].backward()
    self.assertAlmostEqual(model.fusion.weight.grad.item(), 1.25, places=5)
    self.assertAlmostEqual(sum(sample["tasks"][k]["weighted_norm"] for k in ("acoustic", "acoustic_boundary")), .25)
