import json

import pytest
import torch
from torch import nn

from src.phase3d.gradient_diagnostics import measure, summarize


class Toy(nn.Module):
  def __init__(self):
    super().__init__()
    self.fusion = nn.Linear(2, 1, bias=False, dtype=torch.float64)
    self.ipa_head = nn.Linear(1, 1, bias=False, dtype=torch.float64)
    self.acoustic_heads = nn.Linear(1, 1, bias=False, dtype=torch.float64)


def losses(model, vector):
  p = model.fusion.weight.reshape(-1)
  return {
    "ctc": p[0] + 100 * model.ipa_head.weight.sum(),
    "acoustic": (p * p.new_tensor(vector)).sum() + 500 * model.acoustic_heads.weight.sum(),
    "ctc_targets": 3,
    "acoustic_targets": 4,
    "acoustic_reliability_support": 3.5,
  }


@pytest.mark.parametrize("vector,cosine", [([2., 0.], 1.), ([-2., 0.], -1.), ([0., 2.], 0.)])
def test_known_geometry_and_no_gradient_mutation(vector, cosine):
  model = Toy()
  values = losses(model, vector)
  model.fusion.weight.grad = torch.ones_like(model.fusion.weight) * 7
  before = model.fusion.weight.grad.clone()
  rng = torch.random.get_rng_state().clone()
  sample = measure(model, values, {"acoustic": .1}, batch_index=0, optimizer_updates=0)
  assert sample["shared_parameter_count"] == 2
  assert sample["tasks"]["ctc"]["raw_norm"] == pytest.approx(1)
  assert sample["tasks"]["acoustic"]["raw_norm"] == pytest.approx(2)
  assert sample["tasks"]["acoustic"]["weighted_to_ctc_ratio"] == pytest.approx(.2)
  assert sample["cosines"]["ctc__acoustic"] == pytest.approx(cosine)
  assert torch.equal(model.fusion.weight.grad, before)
  assert model.ipa_head.weight.grad is None
  assert model.acoustic_heads.weight.grad is None
  assert torch.equal(torch.random.get_rng_state(), rng)
  (values["ctc"] + .1 * values["acoustic"]).backward()
  assert torch.allclose(model.fusion.weight.grad, before + torch.tensor([[1+.1*vector[0], .1*vector[1]]], dtype=before.dtype))


def test_missing_zero_and_aggregate():
  model = Toy()
  sample = measure(model, losses(model, [-2., 0.]), {"acoustic": .1}, batch_index=0, optimizer_updates=0)
  missing = losses(model, [2., 0.])
  missing["acoustic_reliability_support"] = 0
  absent = measure(model, missing, {"acoustic": .1}, batch_index=1, optimizer_updates=1)
  zero = measure(model, losses(model, [0., 0.]), {"acoustic": .1}, batch_index=2, optimizer_updates=2)
  assert absent["tasks"]["acoustic"]["status"] == "no_support"
  assert absent["tasks"]["acoustic"]["raw_norm"] is None
  assert zero["tasks"]["acoustic"]["status"] == "zero_gradient"
  assert zero["cosines"]["ctc__acoustic"] is None
  assert sample["tasks"]["boundary"]["status"] == "disabled"
  report = summarize([sample, absent, zero])
  assert report["cosines"]["ctc__acoustic"]["negative_fraction"] == 1
  assert report["tasks"]["acoustic"]["weighted_norm"]["count"] == 2
  json.dumps(report, allow_nan=False)


def test_no_shared_parameters():
  model = Toy()
  model.fusion.requires_grad_(False)
  sample = measure(model, losses(model, [1., 0.]), {"acoustic": .1}, batch_index=0, optimizer_updates=0)
  assert sample["tasks"]["ctc"]["status"] == "no_shared_parameters"
  assert sample["cosines"]["ctc__acoustic"] is None


def test_diagnostic_optimizer_step_matches_control():
  model = Toy()
  control = Toy()
  control.load_state_dict(model.state_dict())
  for candidate, enabled in [(model, True), (control, False)]:
    optimizer = torch.optim.AdamW(candidate.parameters(), lr=.001)
    for index in range(2):
      values = losses(candidate, [-2., 1.])
      if enabled:
        measure(candidate, values, {"acoustic": .1}, batch_index=index, optimizer_updates=0)
      ((values["ctc"] + .1 * values["acoustic"]) / 2).backward()
    torch.nn.utils.clip_grad_norm_(candidate.parameters(), 1.)
    optimizer.step()
  for name, value in model.state_dict().items():
    assert torch.equal(value, control.state_dict()[name])
