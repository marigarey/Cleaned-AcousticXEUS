"""Low-dimensional audio-only features and quality indicators."""

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from src.diagnostics.acoustic_features import AcousticConfig, extract_acoustic_features

VERSION = "phase3c-acoustic-v1"
FAILED, INAPPLICABLE, MEASURED = 0, 1, 2


@dataclass(frozen=True)
class Config:
  window_sec: float = 0.025
  hop_sec: float = 0.010
  pitch_floor_hz: float = 50.0
  pitch_ceiling_hz: float = 600.0
  formant_ceiling_hz: float = 5500.0
  band_edges_hz: tuple = (500.0, 1500.0, 3500.0)
  mel_bins: int = 0
  chunk_seconds: float = 20.0


@dataclass
class Track:
  values: np.ndarray
  status: np.ndarray
  reliability: np.ndarray
  times: np.ndarray
  frame_valid: np.ndarray
  groups: dict
  metadata: dict

  @property
  def valid(self):
    return (self.status == MEASURED) & self.frame_valid[:, None]

  @property
  def names(self):
    return [name for names in self.groups.values() for name in names]


def feature_groups(config):
  return {
    "pitch": [
      "f0",
      "log_f0",
      "relative_log_f0",
      "f0_delta",
      "f0_delta2",
      "voicing_probability",
      "pitch_confidence",
    ],
    "formants": [
      f"f{i}_{suffix}"
      for i in range(1, 5)
      for suffix in ("hz", "bandwidth", "log", "delta", "delta2")
    ]
    + [
      f"f{i + 1}_f{i}_{kind}" for i in range(1, 4) for kind in ("ratio", "separation")
    ],
    "energy": [
      "rms",
      "log_rms",
      "dbfs",
      "relative_dbfs",
      "energy_delta",
      "energy_delta2",
      "local_energy_sd",
      "local_dynamic_range",
    ],
    "spectral": [
      "centroid",
      "bandwidth",
      "rolloff",
      "flatness",
      "flux",
      "slope",
      "skewness",
      "kurtosis",
    ]
    + [f"band_ratio_{i}" for i in range(len(config.band_edges_hz) + 1)]
    + [f"logmel_{i}" for i in range(config.mel_bins)],
    "harmonicity": ["periodicity", "hnr"],
    "temporal": [
      "zcr",
      "onset_strength",
      "energy_change",
      "spectral_change",
      "periodicity_change",
    ],
  }


def _delta(values, hop):
  result = np.full_like(values, np.nan)
  result[1:] = np.diff(values, axis=0) / hop
  return result


def _relative(values):
  good = np.isfinite(values)
  return values - np.median(values[good]) if good.any() else values.copy()


def _block(samples, rate, config, core):
  raw = extract_acoustic_features(samples, rate, core, include_evidence=True)
  hop = round(rate * config.hop_sec) / rate
  rms = raw["rms_energy"]
  signal = rms > 1e-7
  clipping = raw["clipping_fraction"]
  integrity = 1 - clipping
  voiced = raw["pitch_voiced"]
  strength = raw["pitch_strength"]
  f0 = raw["f0_hz"]
  f0[(voiced != 1) | ~signal] = np.nan
  unvoiced = (voiced == 0) | ~signal
  # Selected Praat candidate strength is an uncalibrated correlation proxy.
  pitch_quality = np.clip(np.nan_to_num(strength), 0, 1) * integrity
  periodicity = np.where(unvoiced, 0.0, np.clip(strength, 0, 1))
  voicing_probability = np.where(
    voiced == 1, periodicity, np.where(unvoiced, 0, np.nan)
  )
  intensity = raw["intensity_dbfs"]
  log_rms = np.log(np.maximum(rms, 1e-12))
  log_f0 = np.log(f0)

  values, reliability, inapplicable = {}, {}, {}

  def add(name, feature, quality=integrity, na=None):
    values[name] = feature
    reliability[name] = quality
    if na is not None:
      inapplicable[name] = na

  for name, feature in (
    ("f0", f0),
    ("log_f0", log_f0),
    ("relative_log_f0", log_f0),
    ("f0_delta", _delta(f0, hop)),
    ("f0_delta2", _delta(_delta(f0, hop), hop)),
  ):
    add(name, feature, pitch_quality, unvoiced)
  add("voicing_probability", voicing_probability)
  add("pitch_confidence", np.where(unvoiced, 0, strength))
  add("periodicity", periodicity)
  add("hnr", np.where(signal, raw["hnr_db"], np.nan), integrity, ~signal)
  formants = raw["formants_hz"]
  bandwidths = raw["formant_bandwidths_hz"]
  unordered = np.any(np.diff(formants, axis=1) <= 0, axis=1)
  good = (
    signal[:, None]
    & ~unordered[:, None]
    & (formants < config.formant_ceiling_hz)
    & (bandwidths > 0)
    & (bandwidths < rate / 2)
  )
  formants = np.where(good, formants, np.nan)
  bandwidths = np.where(good, bandwidths, np.nan)
  quality = 1 / (1 + bandwidths / formants)
  jumps = _delta(np.log(formants), hop)
  continuity = 1 / (1 + np.abs(np.nan_to_num(jumps)) * hop)
  quality = np.nan_to_num(quality) * continuity * integrity[:, None]
  for index in range(4):
    f = formants[:, index]
    for suffix, feature in zip(
      ("hz", "bandwidth", "log", "delta", "delta2"),
      (f, bandwidths[:, index], np.log(f), _delta(f, hop), _delta(_delta(f, hop), hop)),
      strict=True,
    ):
      add(f"f{index + 1}_{suffix}", feature, quality[:, index], ~signal)
    if index:
      previous = formants[:, index - 1]
      q = np.minimum(quality[:, index], quality[:, index - 1])
      add(f"f{index + 1}_f{index}_ratio", f / previous, q, ~signal)
      add(f"f{index + 1}_f{index}_separation", f - previous, q, ~signal)

  padded = np.pad(intensity, (2, 2), mode="edge") if len(intensity) else np.zeros(4)
  local = np.lib.stride_tricks.sliding_window_view(padded, 5)
  for name, feature in (
    ("rms", rms),
    ("log_rms", log_rms),
    ("dbfs", intensity),
    ("relative_dbfs", intensity),
    ("energy_delta", _delta(log_rms, hop)),
    ("energy_delta2", _delta(_delta(log_rms, hop), hop)),
    ("local_energy_sd", local.std(axis=1)),
    ("local_dynamic_range", np.ptp(local, axis=1)),
  ):
    add(name, feature)

  spectrum = raw["spectrum"]
  totals = spectrum.sum(axis=1, keepdims=True)
  weights = spectrum / np.maximum(totals, 1e-30)
  frequencies = np.fft.rfftfreq(round(rate * config.window_sec), 1 / rate)
  centroid = raw["spectral_centroid_hz"]
  spread = raw["spectral_bandwidth_hz"]
  standardized = (frequencies - centroid[:, None]) / np.maximum(spread[:, None], 1e-9)
  rolloff = frequencies[np.argmax(weights.cumsum(axis=1) >= 0.85, axis=1)]
  guarded = np.maximum(spectrum, 1e-30)
  flatness = np.exp(np.log(guarded).mean(axis=1)) / guarded.mean(axis=1)
  flux = raw["spectral_flux"].copy()
  flux[1:][~(signal[1:] & signal[:-1])] = np.nan
  for name, feature in (
    ("centroid", centroid),
    ("bandwidth", spread),
    ("rolloff", rolloff),
    ("flatness", flatness),
    ("flux", flux),
    ("slope", raw["spectral_slope"]),
    ("skewness", np.sum(weights * standardized**3, axis=1)),
    ("kurtosis", np.sum(weights * standardized**4, axis=1)),
  ):
    add(name, np.where(signal, feature, np.nan), integrity, ~signal)
  edges = (0.0, *config.band_edges_hz, float("inf"))
  for index, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
    feature = weights[:, (frequencies >= lo) & (frequencies < hi)].sum(axis=1)
    add(f"band_ratio_{index}", np.where(signal, feature, np.nan), integrity, ~signal)
  if config.mel_bins:
    mel = 2595 * np.log10(1 + frequencies / 700)
    edges_mel = np.linspace(0, mel[-1], config.mel_bins + 2)
    for index in range(config.mel_bins):
      lo, mid, hi = edges_mel[index : index + 3]
      filters = np.maximum(
        0, np.minimum((mel - lo) / (mid - lo), (hi - mel) / (hi - mid))
      )
      add(f"logmel_{index}", np.log(np.maximum(spectrum @ filters, 1e-12)))
  add("zcr", raw["zero_crossing_rate"])
  add("onset_strength", np.maximum(0, _delta(log_rms, hop)))
  add("energy_change", np.abs(_delta(log_rms, hop)))
  add("spectral_change", _delta(flux, hop), integrity, ~signal)
  add("periodicity_change", _delta(periodicity, hop))
  names = [name for names in feature_groups(config).values() for name in names]
  matrix = np.column_stack([values[name] for name in names]).astype(np.float32)
  valid = np.isfinite(matrix)
  na = np.column_stack(
    [inapplicable.get(name, np.zeros(len(matrix), dtype=bool)) for name in names]
  )
  status = np.where(valid, MEASURED, np.where(na, INAPPLICABLE, FAILED)).astype(
    np.uint8
  )
  rel = np.column_stack([reliability[name] for name in names]).astype(np.float32)
  rel[~valid] = 0
  return matrix, status, rel


def extract(samples, rate, config=None, *, offset=0.0, original=None):
  """Chunk waveform DSP; return compact [frame, feature] arrays on source time."""
  started = perf_counter()
  config = config or Config()
  samples = np.asarray(samples, dtype=np.float32)
  window, hop = round(rate * config.window_sec), round(rate * config.hop_sec)
  if (
    samples.ndim != 1
    or not samples.size
    or not np.isfinite(samples).all()
    or window < 2
    or hop < 1
    or config.chunk_seconds <= 0
    or config.mel_bins < 0
    or not 0 < config.pitch_floor_hz < config.pitch_ceiling_hz < rate / 2
    or not 0 < config.formant_ceiling_hz < rate / 2
    or tuple(sorted(set(config.band_edges_hz))) != tuple(config.band_edges_hz)
    or any(not 0 < edge < rate / 2 for edge in config.band_edges_hz)
  ):
    raise ValueError("Invalid waveform or acoustic analysis settings")
  core = AcousticConfig(
    sample_rate=rate,
    window_sec=window / rate,
    hop_sec=hop / rate,
    pitch_floor_hz=config.pitch_floor_hz,
    pitch_ceiling_hz=config.pitch_ceiling_hz,
    formant_ceiling_hz=config.formant_ceiling_hz,
    mfcc_count=0,
  )
  groups = feature_groups(config)
  count = max(0, (len(samples) - window) // hop + 1)
  width = sum(map(len, groups.values()))
  values = np.empty((count, width), dtype=np.float32)
  status = np.empty((count, width), dtype=np.uint8)
  reliability = np.empty_like(values)
  block = max(1, round(config.chunk_seconds * rate / hop))
  # Context covers Praat's longest pitch/HNR window and derivative history.
  halo = max(4, int(np.ceil(max(0.12, 8 / config.pitch_floor_hz) * rate / hop)))
  for first in range(0, count, block):
    end = min(count, first + block)
    left, right = max(0, first - halo), min(count, end + halo)
    decoded = _block(
      samples[left * hop : (right - 1) * hop + window], rate, config, core
    )
    for output, part in zip((values, status, reliability), decoded, strict=True):
      output[first:end] = part[first - left : end - left]
  names = [name for entries in groups.values() for name in entries]
  for name in ("relative_dbfs", "relative_log_f0"):
    index = names.index(name)
    values[:, index] = _relative(values[:, index])
  return Track(
    values,
    status,
    reliability,
    offset + (np.arange(count) * hop + window / 2) / rate,
    np.ones(count, dtype=bool),
    groups,
    {
      "version": VERSION,
      "config": asdict(config),
      "sample_rate": rate,
      "waveform_samples": len(samples),
      "duration_sec": len(samples) / rate,
      "time_offset_sec": offset,
      "original_audio": original or {},
      "hop_sec": hop / rate,
      "window_sec": window / rate,
      "extraction_seconds": perf_counter() - started,
    },
  )
