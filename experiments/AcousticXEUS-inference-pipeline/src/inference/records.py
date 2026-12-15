"""Validated prediction JSONL records."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PredictionRecord:
  utt_id: str
  dataset: str
  language: str
  audio_path: str
  audio_duration_sec: float | None
  reference_ipa: str | None
  raw_predicted_phones: str | None
  processed_ipa: str | None
  inference_latency_sec: float | None
  model_id: str
  model_revision: str
  error: str | None
  audio_sha256: str | None = None

  def __post_init__(self) -> None:
    if not self.utt_id or not self.dataset or not self.language:
      raise ValueError("utt_id, dataset, and language must be nonempty")
    succeeded = self.error is None
    if succeeded and (self.raw_predicted_phones is None or self.processed_ipa is None):
      raise ValueError(
        "Successful predictions require raw and processed transcriptions"
      )
    if not succeeded and (
      self.raw_predicted_phones is not None or self.processed_ipa is not None
    ):
      raise ValueError("Failed predictions cannot contain transcriptions")

  def to_dict(self) -> dict[str, Any]:
    result = asdict(self)
    if self.audio_sha256 is None:
      del result["audio_sha256"]
    return result
