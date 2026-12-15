import pytest

from src.profiling.stats import summarize


def test_profile_summary_and_p95() -> None:
  result = summarize([1.0, 2.0, 3.0, 4.0, 100.0])
  assert result["median_sec"] == 3.0
  assert result["mean_sec"] == 22.0
  assert result["p95_sec"] == 100.0
  assert result["stddev_sec"] == pytest.approx(39.012818)
