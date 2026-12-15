"""Training-only feature statistics and metadata-free inference fallback."""

from collections import defaultdict

import numpy as np

MODES = ("raw", "log", "standard", "robust", "utterance", "speaker")


def _moments(values, valid):
  safe = np.where(valid, values, 0).astype(np.float64)
  return np.stack((valid.sum(axis=0), safe.sum(axis=0), np.square(safe).sum(axis=0)))


def _stats(moments):
  count, sums, squares = moments
  mean = sums / np.maximum(1, count)
  std = np.sqrt(np.maximum(0, squares / np.maximum(1, count) - mean**2))
  return {
    "count": count.astype(int).tolist(),
    "center": mean.tolist(),
    "scale": np.where(std > 1e-6, std, 1).tolist(),
  }


def fit(records, *, names, capacity=4096, seed=0, speaker_min_frames=30):
  """Stream (partition, speaker, aligned Track) entries with a bounded reservoir."""
  if capacity < 1 or speaker_min_frames < 2:
    raise ValueError("Invalid normalization sample budget")
  rng = np.random.default_rng(seed)
  total = np.zeros((3, len(names)))
  speakers = defaultdict(lambda: np.zeros_like(total))
  reservoirs = [np.empty((0, 2)) for _ in names]
  count = 0
  for partition, speaker, track in records:
    if partition != "training":
      raise ValueError("Acoustic normalization can only fit admitted training examples")
    if track.names != names:
      raise ValueError("Unexpected acoustic feature schema")
    moments = _moments(track.values, track.valid)
    total += moments
    if speaker:
      speakers[speaker] += moments
    for index, reservoir in enumerate(reservoirs):
      observed = track.values[track.valid[:, index], index]
      if len(observed):
        pool = np.concatenate(
          (reservoir, np.column_stack((rng.random(len(observed)), observed)))
        )
        if len(pool) > capacity:
          pool = pool[np.argpartition(pool[:, 0], capacity - 1)[:capacity]]
        reservoirs[index] = pool
    count += 1
  quantiles = np.asarray(
    [
      np.quantile(row[:, 1], [0.25, 0.5, 0.75]) if len(row) else (0, 0, 0)
      for row in reservoirs
    ]
  )
  width = quantiles[:, 2] - quantiles[:, 0]
  return {
    "names": names,
    "examples": count,
    "standard": _stats(total),
    "robust": {
      "center": quantiles[:, 1].tolist(),
      "scale": np.where(width > 1e-6, width, 1).tolist(),
    },
    "speakers": {name: _stats(moments) for name, moments in sorted(speakers.items())},
    "speaker_min_frames": speaker_min_frames,
    "reservoir_capacity": capacity,
  }


def transform(track, mode, stats=None, *, speaker=None):
  if mode not in MODES:
    raise ValueError(f"Unknown acoustic normalization {mode}")
  if stats is not None and stats["names"] != track.names:
    raise ValueError("Saved acoustic normalization schema differs")
  values = track.values.copy()
  valid = track.valid
  if mode in {"standard", "robust"}:
    if not stats:
      raise ValueError(f"{mode} requires saved training normalization")
    values = (values - np.asarray(stats[mode]["center"])) / np.asarray(
      stats[mode]["scale"]
    )
  elif mode in {"utterance", "speaker"}:
    local = _stats(_moments(values, valid))
    center, scale = np.array(local["center"]), np.array(local["scale"])
    sufficient = np.array(local["count"]) >= 2
    center = np.where(sufficient, center, 0)
    scale = np.where(sufficient, scale, 1)
    saved = (
      stats.get("speakers", {}).get(speaker) if mode == "speaker" and stats else None
    )
    if saved:
      known = np.array(saved["count"]) >= stats["speaker_min_frames"]
      center = np.where(known, saved["center"], center)
      scale = np.where(known, saved["scale"], scale)
    values = (values - center) / scale
  elif mode == "log":
    keep = [
      name == "f0"
      or name == "rms"
      or name.endswith(("_hz", "_bandwidth", "_ratio"))
      or name in {"centroid", "bandwidth", "rolloff"}
      for name in track.names
    ]
    values[:, keep] = np.log(np.maximum(values[:, keep], 1e-12))
  return np.where(valid, values, 0).astype(np.float32)
