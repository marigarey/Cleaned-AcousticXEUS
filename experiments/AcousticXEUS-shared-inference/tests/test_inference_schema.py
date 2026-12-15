import pytest

from src.inference.records import PredictionRecord


def test_prediction_schema_success_and_failure() -> None:
  common = dict(
    utt_id="u",
    dataset="d",
    language="l",
    audio_path="a.wav",
    audio_duration_sec=1.0,
    reference_ipa="a",
    inference_latency_sec=0.1,
    model_id="m",
    model_revision="r",
  )
  assert PredictionRecord(
    **common, raw_predicted_phones="a", processed_ipa="a", error=None
  )
  assert PredictionRecord(
    **common, raw_predicted_phones=None, processed_ipa=None, error="bad"
  )
  with pytest.raises(ValueError):
    PredictionRecord(
      **common, raw_predicted_phones=None, processed_ipa=None, error=None
    )
