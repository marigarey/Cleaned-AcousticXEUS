"""Timestamp-preserving acoustic features adapted from the wav2ipa pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.fft import dct

from src.artifacts import atomic_savez, atomic_write_json, sha256_json
from src.audio import load_audio, loading
from src.datasets.manifest import audio_sha256, load_manifest


def implementation_fingerprint() -> str:
  return sha256_json(
    {
      "features": audio_sha256(__file__),
      "audio_loading": audio_sha256(loading.__file__),
      "libraries": {
        name: version(name)
        for name in ("numpy", "scipy", "soundfile", "praat-parselmouth")
      },
      "libsndfile": sf.__libsndfile_version__,
    }
  )


@dataclass(frozen=True)
class AcousticConfig:
  sample_rate: int = 16_000
  window_sec: float = 0.025
  hop_sec: float = 0.010
  pitch_floor_hz: float = 50.0
  pitch_ceiling_hz: float = 600.0
  formant_ceiling_hz: float = 5500.0
  formant_count: int = 4
  mfcc_count: int = 13

  @property
  def fingerprint(self) -> str:
    return sha256_json(asdict(self))


def _frames(
  samples: np.ndarray, window: int, hop: int
) -> tuple[np.ndarray, np.ndarray]:
  if len(samples) < window:
    return np.empty((0, window), dtype=np.float32), np.empty(0, dtype=np.int64)
  frames = np.lib.stride_tricks.sliding_window_view(samples, window)[::hop].copy()
  return frames, np.arange(len(frames), dtype=np.int64) * hop


def _praat(
  samples: np.ndarray, centers: np.ndarray, config: AcousticConfig, evidence=False
) -> dict[str, np.ndarray]:
  import parselmouth as pm

  count = len(centers)
  f0 = np.full(count, np.nan)
  hnr = np.full(count, np.nan)
  formants = np.full((count, config.formant_count), np.nan)
  bandwidths = np.full_like(formants, np.nan)
  strength = np.full(count, np.nan)
  voiced = np.full(count, np.nan)
  extra = {"pitch_strength": strength, "pitch_voiced": voiced} if evidence else {}
  if not count:
    return {
      "f0_hz": f0,
      "hnr_db": hnr,
      "formants_hz": formants,
      "formant_bandwidths_hz": bandwidths,
      **extra,
    }
  sound = pm.Sound(samples, sampling_frequency=config.sample_rate)
  nearest = pm.ValueInterpolation.NEAREST

  def estimate(method, **kwargs):
    try:
      return method(**kwargs)
    except pm.PraatError:
      if not evidence:
        raise
      return None

  if sound.duration >= 3 / config.pitch_floor_hz:
    pitch = estimate(
      sound.to_pitch_ac,
      time_step=config.hop_sec,
      pitch_floor=config.pitch_floor_hz,
      pitch_ceiling=config.pitch_ceiling_hz,
    )
    if pitch is not None:
      f0 = np.asarray(
        [pitch.get_value_at_time(time, interpolation=nearest) for time in centers]
      )
      if evidence:
        indices = np.rint((centers - pitch.x1) / pitch.dx).astype(int)
        valid = (indices >= 0) & (indices < pitch.n_frames)
        candidates = pitch.selected_array
        strength[valid] = candidates["strength"][indices[valid]]
        voiced[valid] = candidates["frequency"][indices[valid]] > 0
        f0[~valid] = np.nan
  if sound.duration >= 6 / config.pitch_floor_hz:
    harmonicity = estimate(
      sound.to_harmonicity_cc,
      time_step=config.hop_sec,
      minimum_pitch=config.pitch_floor_hz,
    )
    if harmonicity is not None:
      hnr = np.asarray(
        [harmonicity.get_value(time, interpolation=nearest) for time in centers]
      )
      hnr[hnr <= -199.0] = np.nan
  if sound.duration >= 0.06:
    tracker = estimate(
      sound.to_formant_burg,
      time_step=config.hop_sec,
      maximum_formant=config.formant_ceiling_hz,
      max_number_of_formants=config.formant_count,
      window_length=0.025,
      pre_emphasis_from=50.0,
    )
    if tracker is not None:
      for row, center in enumerate(centers):
        for number in range(1, config.formant_count + 1):
          formants[row, number - 1] = tracker.get_value_at_time(number, center)
          bandwidths[row, number - 1] = tracker.get_bandwidth_at_time(number, center)
  f0[f0 <= 0] = np.nan
  formants[(formants <= 0) | (formants >= config.sample_rate / 2)] = np.nan
  bandwidths[(bandwidths <= 0) | ~np.isfinite(formants)] = np.nan
  return {
    "f0_hz": f0,
    "hnr_db": hnr,
    "formants_hz": formants,
    "formant_bandwidths_hz": bandwidths,
    **extra,
  }


def extract_acoustic_features(
  samples: np.ndarray,
  sample_rate: int,
  config: AcousticConfig | None = None,
  *,
  include_evidence: bool = False,
) -> dict[str, Any]:
  config = config or AcousticConfig(sample_rate=sample_rate)
  if sample_rate != config.sample_rate:
    raise ValueError("Waveform must already use the configured diagnostic sample rate")
  samples = np.asarray(samples, dtype=np.float32)
  if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
    raise ValueError("Expected a nonempty finite mono waveform")
  window, hop = (
    round(config.window_sec * sample_rate),
    round(config.hop_sec * sample_rate),
  )
  frames, starts = _frames(samples, window, hop)
  centers = (starts + window / 2) / sample_rate
  if not len(frames):
    spectrum = np.empty((0, window // 2 + 1))
  else:
    spectrum = np.abs(np.fft.rfft(frames * np.hanning(window), axis=1)) ** 2
  frequencies = np.fft.rfftfreq(window, 1 / sample_rate)
  energy = spectrum.sum(axis=1, keepdims=True)
  weights = np.divide(spectrum, energy, out=np.zeros_like(spectrum), where=energy > 0)
  centroid = weights @ frequencies
  variance = (weights * (frequencies - centroid[:, None]) ** 2).sum(axis=1)
  bandwidth = np.sqrt(variance)
  log_power = np.log(np.maximum(spectrum, 1e-12))
  x = frequencies - frequencies.mean()
  slope = (log_power @ x) / np.dot(x, x) if len(frames) else np.empty(0)
  normalized_spectrum = np.divide(
    spectrum, energy, out=np.zeros_like(spectrum), where=energy > 0
  )
  flux = np.full(len(frames), np.nan)
  if len(frames) > 1:
    flux[1:] = np.linalg.norm(np.diff(normalized_spectrum, axis=0), axis=1)
  rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
  intensity = 20 * np.log10(np.maximum(rms, 1e-12))
  zcr = (
    np.mean(np.diff(frames >= 0, axis=1) != 0, axis=1) if len(frames) else np.empty(0)
  )
  cepstrum = dct(log_power, type=2, axis=1, norm="ortho")[:, : config.mfcc_count]
  praat = _praat(samples, centers, config, evidence=include_evidence)
  f0 = praat["f0_hz"]
  voicing_probability = np.where(
    np.isfinite(f0), 1 / (1 + np.exp(-(praat["hnr_db"] - 2) / 3)), 0.0
  )
  formants = praat["formants_hz"]
  formant_reliability = np.where(
    np.isfinite(formants),
    np.clip((praat["hnr_db"][:, None] + 5) / 20, 0, 1)
    * np.clip(1 - praat["formant_bandwidths_hz"] / np.maximum(formants, 1), 0, 1),
    0,
  )
  return {
    "frame_start_sample": starts,
    "frame_center_seconds": centers,
    "frame_window_seconds": np.asarray(config.window_sec),
    "frame_hop_seconds": np.asarray(config.hop_sec),
    "f0_hz": f0,
    "formants_hz": formants,
    "formant_bandwidths_hz": praat["formant_bandwidths_hz"],
    "intensity_dbfs": intensity,
    "rms_energy": rms,
    "voicing_probability": voicing_probability,
    "hnr_db": praat["hnr_db"],
    "spectral_centroid_hz": centroid,
    "spectral_bandwidth_hz": bandwidth,
    "spectral_slope": slope,
    "spectral_flux": flux,
    "zero_crossing_rate": zcr,
    "cepstral": cepstrum,
    "formant_reliability": formant_reliability,
    "missing_f0": ~np.isfinite(f0),
    "missing_formants": ~np.isfinite(formants),
    "configuration_fingerprint": np.asarray(config.fingerprint),
    **(
      {
        "pitch_strength": praat["pitch_strength"],
        "pitch_voiced": praat["pitch_voiced"],
        "spectrum": spectrum,
        "clipping_fraction": np.mean(np.abs(frames) >= 0.999, axis=1),
      }
      if include_evidence
      else {}
    ),
  }


def extract_manifest(
  manifest: str | Path,
  output: str | Path,
  config: AcousticConfig,
  *,
  resume: bool = True,
  verify_audio: bool = False,
) -> dict[str, Any]:
  root = Path(output)
  root.mkdir(parents=True, exist_ok=True)
  records = load_manifest(manifest)
  completed, skipped = 0, 0
  index = []
  implementation = implementation_fingerprint()
  for record in records:
    path = Path(manifest).resolve().parent / Path(record.audio_path).expanduser()
    destination = root / "features" / f"{sha256_json(record.utt_id)}.npz"
    source_hash = (
      audio_sha256(path)
      if verify_audio or not record.audio_sha256
      else record.audio_sha256
    )
    if record.audio_sha256 is not None and source_hash != record.audio_sha256:
      raise ValueError(f"{record.utt_id}: acoustic input fingerprint mismatch")
    cache_key = sha256_json({"source": source_hash, "config": config.fingerprint})
    if resume and destination.is_file():
      with np.load(destination, allow_pickle=False) as archive:
        verified_environment = (
          "implementation_sha256" in archive
          and str(archive["implementation_sha256"]) == implementation
        )
        if str(archive["cache_key"]) == cache_key and (
          verified_environment or not verify_audio
        ):
          skipped += 1
          index.append(
            {
              "utt_id": record.utt_id,
              "path": str(destination.resolve()),
              "cache_key": cache_key,
              **({"sha256": audio_sha256(destination)} if verified_environment else {}),
            }
          )
          continue
    audio = load_audio(path, config.sample_rate)
    features = extract_acoustic_features(audio.samples, audio.sample_rate, config)
    atomic_savez(
      destination,
      **features,
      cache_key=np.asarray(cache_key),
      source_audio_sha256=np.asarray(source_hash),
      original_sample_rate=np.asarray(audio.original_sample_rate),
      diagnostic_sample_rate=np.asarray(audio.sample_rate),
      implementation_sha256=np.asarray(implementation),
    )
    completed += 1
    index.append(
      {
        "utt_id": record.utt_id,
        "path": str(destination.resolve()),
        "cache_key": cache_key,
        "sha256": audio_sha256(destination),
      }
    )
  report = {
    "manifest": str(manifest),
    "manifest_sha256": audio_sha256(manifest),
    "configuration": asdict(config),
    "configuration_fingerprint": config.fingerprint,
    "implementation_sha256": implementation,
    "utterances": len(records),
    "extracted": completed,
    "resumed": skipped,
    "index": index,
  }
  atomic_write_json(root / "features.index.json", report)
  return report


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--manifest", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--sample-rate", type=int, default=16_000)
  parser.add_argument("--no-resume", action="store_true")
  args = parser.parse_args()
  report = extract_manifest(
    args.manifest,
    args.output,
    AcousticConfig(sample_rate=args.sample_rate),
    resume=not args.no_resume,
  )
  print(
    json.dumps(
      {key: value for key, value in report.items() if key != "index"}, indent=2
    )
  )


if __name__ == "__main__":
  main()
