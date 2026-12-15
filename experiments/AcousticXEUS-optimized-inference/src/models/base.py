"""Stable interface for baseline and future phone recognizers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Transcription:
  raw_phones: str
  processed_ipa: str

  def to_dict(self) -> dict[str, str]:
    return asdict(self)


@dataclass(frozen=True)
class ModelMetadata:
  model_id: str
  revision: str
  upstream_source_revision: str
  sampling_rate: int
  precision: str
  device: str
  interctc_layers: tuple[int, ...]
  interctc_conditioning: bool
  parameter_count: int
  trainable_parameter_count: int
  vocabulary_size: int
  snapshot_path: str
  checkpoint_sha256: str
  config_sha256: str
  vocabulary_sha256: str

  def to_dict(self) -> dict[str, Any]:
    data = asdict(self)
    data["interctc_layers"] = list(self.interctc_layers)
    return data


class BasePhoneRecognizer(ABC):
  """Minimal inference-only contract for universal phone recognizers."""

  @classmethod
  @abstractmethod
  def load(cls, *, device: str = "cpu", precision: str = "float32", **kwargs: Any):
    raise NotImplementedError

  @abstractmethod
  def transcribe(
    self, waveform: np.ndarray, sampling_rate: int = 16_000
  ) -> Transcription:
    raise NotImplementedError

  def transcribe_batch(
    self, waveforms: Sequence[np.ndarray], sampling_rate: int = 16_000
  ) -> list[Transcription]:
    """Safe fallback when variable-length upstream padding is not equivalent.

    The pinned upstream ``transcribe`` assigns the padded width as every item's
    length and has no attention-mask argument. Sequential inference therefore
    preserves exact single-utterance semantics for variable-length batches.
    """
    return [self.transcribe(waveform, sampling_rate) for waveform in waveforms]

  @abstractmethod
  def frame_logits(
    self, waveform: np.ndarray, sampling_rate: int = 16_000
  ) -> np.ndarray:
    raise NotImplementedError

  @property
  @abstractmethod
  def vocabulary(self) -> tuple[str, ...]:
    raise NotImplementedError

  @property
  @abstractmethod
  def metadata(self) -> ModelMetadata:
    raise NotImplementedError

  @abstractmethod
  def parameter_counts(self) -> tuple[int, int]:
    raise NotImplementedError
