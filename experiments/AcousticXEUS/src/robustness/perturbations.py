"""Deterministic signal transformations with explicit reference-validity policy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, fftconvolve, resample, sosfilt


@dataclass(frozen=True)
class PerturbationResult:
  samples: np.ndarray
  name: str
  strength: float
  seed: int
  reference_policy: str
  method: str
  parameters: dict[str, float | str]
  may_cross_phonetic_boundary: bool


def perturb(
  samples: np.ndarray,
  sample_rate: int,
  name: str,
  strength: float,
  *,
  seed: int = 0,
  background: np.ndarray | None = None,
) -> PerturbationResult:
  x = np.asarray(samples, dtype=np.float32)
  if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
    raise ValueError("Perturbation input must be finite mono audio")
  rng = np.random.default_rng(seed)
  policy = "reference_preserving_candidate"
  if name == "gain":
    output = x * 10 ** (strength / 20)
    method = "linear amplitude scaling in dB"
  elif name in {"noise", "background_music"}:
    if name == "background_music" and background is None:
      raise ValueError("background_music requires an explicit background waveform")
    noise = (
      rng.standard_normal(len(x))
      if background is None
      else np.resize(background, len(x))
    )
    noise = noise / max(float(np.sqrt(np.mean(noise**2))), 1e-12)
    signal_rms = max(float(np.sqrt(np.mean(x**2))), 1e-12)
    noise *= signal_rms / 10 ** (strength / 20)
    output = x + noise
    method = "RMS-calibrated additive mixture; strength is SNR dB"
  elif name == "reverberation":
    decay_seconds = strength
    impulse = np.exp(
      -np.arange(max(1, round(sample_rate * decay_seconds)))
      / (sample_rate * decay_seconds)
    )
    impulse[0] = 1
    impulse /= np.sqrt(np.sum(impulse**2))
    output = fftconvolve(x, impulse, mode="full")[: len(x)]
    method = "deterministic exponential room impulse response convolution"
  elif name in {"lowpass", "highpass"}:
    sos = butter(6, strength, btype=name, fs=sample_rate, output="sos")
    output = sosfilt(sos, x)
    method = "sixth-order Butterworth filtering; strength is cutoff Hz"
  elif name == "pitch":
    import torch
    import torchaudio.functional as audio_functional

    output = (
      audio_functional.pitch_shift(torch.from_numpy(x), sample_rate, strength)
      .detach()
      .cpu()
      .numpy()
    )
    method = "torchaudio phase-vocoder pitch_shift; strength is semitones"
  elif name in {"speaking_rate", "duration"}:
    if strength <= 0:
      raise ValueError("Rate factor must be positive")
    output = resample(x, max(1, round(len(x) / strength)))
    method = (
      "Fourier resampling; rate/duration and F0 both require achieved-effect audit"
    )
    policy = "phonetic_sensitivity"
  elif name == "formant":
    if strength <= 0:
      raise ValueError("Formant ratio must be positive")
    size = 1 << (len(x) - 1).bit_length()
    spectrum = np.fft.rfft(x, n=size)
    bins = np.arange(len(spectrum)) / strength
    real = np.interp(bins, np.arange(len(spectrum)), spectrum.real, left=0, right=0)
    imaginary = np.interp(
      bins, np.arange(len(spectrum)), spectrum.imag, left=0, right=0
    )
    output = np.fft.irfft(real + 1j * imaginary, n=size)[: len(x)]
    method = "global spectral-axis warp; achieved F0/formants must be measured"
    policy = "phonetic_sensitivity"
  else:
    raise ValueError(f"Unknown perturbation {name!r}")
  output = np.nan_to_num(output).astype(np.float32)
  peak = float(np.max(np.abs(output)))
  if peak > 1:
    output /= peak
  return PerturbationResult(
    output,
    name,
    float(strength),
    seed,
    policy,
    method,
    {"strength": float(strength), "sample_rate": sample_rate},
    policy != "reference_preserving_candidate",
  )
