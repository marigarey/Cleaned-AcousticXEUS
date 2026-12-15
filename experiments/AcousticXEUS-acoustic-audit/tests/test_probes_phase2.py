import numpy as np
import pytest

from src.probes.targets import valid_target_mask
from src.probes.training import ProbeSplit, train_probe, validate_split_isolation


def _split(offset: int, speakers: list[str]) -> ProbeSplit:
  x = np.arange(offset, offset + len(speakers) * 2, dtype=float).reshape(-1, 2)
  y = x[:, 0] * 0.5
  return ProbeSplit(x, y, np.asarray(speakers), np.asarray(["eng"] * len(speakers)))


def test_probe_target_mask_preserves_missing_values() -> None:
  np.testing.assert_array_equal(
    valid_target_mask(np.asarray([1.0, np.nan, 2.0])), [True, False, True]
  )


def test_probe_split_isolation_and_linear_training() -> None:
  train = _split(0, ["a", "b", "c"])
  validation = _split(10, ["d", "e"])
  test = _split(20, ["f", "g"])
  result = train_probe(train, validation, test, task="regression")
  assert result["test"]["rmse"] < 1e-3
  with pytest.raises(ValueError, match="not disjoint"):
    validate_split_isolation(train, _split(10, ["a", "e"]), test)
