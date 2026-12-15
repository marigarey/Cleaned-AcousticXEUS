"""Audio loading for the unmodified 16 kHz PhoneticXEUS input contract."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


class AudioError(ValueError):
  """An actionable audio decoding or validation failure."""


@dataclass(frozen=True)
class AudioData:
  samples: np.ndarray
  sample_rate: int
  original_sample_rate: int
  original_channels: int
  original_frames: int
  duration_sec: float
  path: str


def _validate(samples: np.ndarray, path: Path) -> None:
  if samples.ndim != 1:
    raise AudioError(
      f"Expected mono audio after conversion, got {samples.shape}: {path}"
    )
  if samples.size == 0:
    raise AudioError(f"Audio is empty: {path}")
  if not np.isfinite(samples).all():
    raise AudioError(f"Audio contains NaN or infinite samples: {path}")


def load_audio(path: str | Path, target_rate: int = 16_000) -> AudioData:
  """Load WAV/FLAC, average channels, and resample once to ``target_rate``.

  SoundFile converts integer PCM to floating point using the format's declared
  scale. Floating-point PCM is preserved as floating point; no normalization,
  clipping, trimming, VAD, or other signal processing is applied.
  """
  audio_path = Path(path).expanduser()
  if audio_path.suffix.lower() not in {".wav", ".flac"}:
    raise AudioError(
      f"Unsupported audio extension {audio_path.suffix!r}; expected .wav or .flac"
    )
  if not audio_path.is_file():
    raise AudioError(f"Audio file does not exist or is not a file: {audio_path}")
  if target_rate <= 0:
    raise AudioError(f"Target sample rate must be positive, got {target_rate}")

  try:
    info = sf.info(audio_path)
    samples, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
  except (OSError, RuntimeError, sf.LibsndfileError) as exc:
    raise AudioError(f"Could not decode {audio_path}: {exc}") from exc

  if samples.shape[1] > 1:
    samples = samples.mean(axis=1, dtype=np.float32)
  else:
    samples = samples[:, 0]
  samples = np.ascontiguousarray(samples, dtype=np.float32)
  _validate(samples, audio_path)

  if sample_rate != target_rate:
    factor = gcd(int(sample_rate), target_rate)
    samples = resample_poly(
      samples, target_rate // factor, int(sample_rate) // factor
    ).astype(np.float32, copy=False)
    samples = np.ascontiguousarray(samples)
    _validate(samples, audio_path)

  return AudioData(
    samples=samples,
    sample_rate=target_rate,
    original_sample_rate=int(sample_rate),
    original_channels=int(info.channels),
    original_frames=int(info.frames),
    duration_sec=float(info.frames / info.samplerate),
    path=str(audio_path.resolve()),
  )
