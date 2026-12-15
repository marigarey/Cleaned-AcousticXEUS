from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio import AudioError, load_audio


def test_load_resamples_integer_pcm_and_preserves_metadata(tmp_path: Path) -> None:
  path = tmp_path / "tone.wav"
  samples = (np.sin(np.linspace(0, 20, 8_000)) * 20_000).astype(np.int16)
  sf.write(path, samples, 8_000, subtype="PCM_16")
  audio = load_audio(path)
  assert audio.samples.dtype == np.float32
  assert audio.samples.shape == (16_000,)
  assert audio.original_sample_rate == 8_000
  assert audio.duration_sec == pytest.approx(1.0)


def test_load_downmixes_stereo(tmp_path: Path) -> None:
  path = tmp_path / "stereo.flac"
  samples = np.column_stack((np.ones(160), -np.ones(160))).astype(np.float32)
  sf.write(path, samples, 16_000)
  audio = load_audio(path)
  assert audio.original_channels == 2
  assert np.max(np.abs(audio.samples)) < 1e-4


@pytest.mark.parametrize("name", ["missing.wav", "audio.mp3"])
def test_invalid_audio_is_actionable(tmp_path: Path, name: str) -> None:
  with pytest.raises(AudioError):
    load_audio(tmp_path / name)
