from pathlib import Path

import numpy as np
import soundfile as sf

from src.datasets.manifest import ManifestRecord, write_manifest
from src.diagnostics.acoustic_alignment import PhoneInterval, frame_interval_membership
from src.diagnostics.acoustic_features import (
  AcousticConfig,
  extract_acoustic_features,
  extract_manifest,
)


def test_acoustic_frame_timestamps_and_phone_membership() -> None:
  rate = 16_000
  samples = np.sin(2 * np.pi * 120 * np.arange(rate // 5) / rate).astype(np.float32)
  config = AcousticConfig(sample_rate=rate)
  features = extract_acoustic_features(samples, rate, config)
  centers = features["frame_center_seconds"]
  np.testing.assert_allclose(centers, (features["frame_start_sample"] + 200) / rate)
  owners = frame_interval_membership(
    centers,
    [PhoneInterval("a", 0, 0.1), PhoneInterval("b", 0.1, 0.2)],
    0.2,
  )
  assert set(owners) <= {0, 1}
  assert features["formants_hz"].shape[1] == 4
  assert features["cepstral"].shape[1] == 13


def test_acoustic_cache_invalidation(tmp_path: Path) -> None:
  audio = tmp_path / "a.wav"
  sf.write(audio, np.zeros(1600, dtype=np.float32), 16_000)
  manifest = tmp_path / "manifest.jsonl"
  write_manifest(
    [ManifestRecord("u", str(audio), "toy", "eng", "s", "test", "a", 0.1)],
    manifest,
  )
  output = tmp_path / "features"
  first = extract_manifest(manifest, output, AcousticConfig())
  second = extract_manifest(manifest, output, AcousticConfig())
  changed = extract_manifest(manifest, output, AcousticConfig(hop_sec=0.005))
  assert first["extracted"] == 1
  assert second["resumed"] == 1
  assert changed["extracted"] == 1
