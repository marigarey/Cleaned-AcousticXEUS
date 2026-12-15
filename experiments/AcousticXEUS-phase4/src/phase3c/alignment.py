"""Mask-aware alignment on absolute frame-center timestamps."""

from time import perf_counter

import numpy as np

from .acoustic import FAILED, MEASURED, Track


def align(track, centers, frame_valid, *, method="nearest", receptive_field_sec=0.025):
  started = perf_counter()
  centers = np.asarray(centers, dtype=float)
  frame_valid = np.asarray(frame_valid, dtype=bool)
  if (
    method not in {"nearest", "linear", "weighted", "pool"}
    or frame_valid.shape != centers.shape
    or centers.ndim != 1
    or not np.isfinite(centers).all()
    or np.any(np.diff(centers) <= 0)
    or not np.isfinite(receptive_field_sec)
    or receptive_field_sec <= 0
  ):
    raise ValueError("Invalid neural frame grid or alignment configuration")
  times = track.times
  hop = track.metadata["hop_sec"]
  valid = track.valid
  shape = (len(centers), track.values.shape[1])
  values = np.full(shape, np.nan, np.float32)
  status = np.full(shape, FAILED, np.uint8)
  reliability = np.zeros(shape, np.float32)
  if len(times):
    # A physically missing observation forms a break, even inside the averaging window.
    for target, center in enumerate(centers):
      if (
        not frame_valid[target]
        or center < times[0] - hop / 2 - 1e-9
        or center > times[-1] + hop / 2 + 1e-9
      ):
        continue
      right = np.searchsorted(times, center)
      before, after = max(0, right - 1), min(right, len(times) - 1)
      nearest = min((before, after), key=lambda i: abs(times[i] - center))
      status[target] = track.status[nearest]
      if not track.frame_valid[nearest]:
        status[target] = FAILED
      if method == "nearest" or (
        method == "linear" and abs(times[nearest] - center) < 1e-9
      ):
        keep = valid[nearest]
        values[target, keep] = track.values[nearest, keep]
        reliability[target, keep] = track.reliability[nearest, keep]
        continue
      status[target, status[target] == MEASURED] = FAILED
      if method == "linear":
        if before == after or times[after] - times[before] > 1.5 * hop:
          continue
        keep = valid[before] & valid[after]
        weight = (center - times[before]) / (times[after] - times[before])
        values[target, keep] = (1 - weight) * track.values[
          before, keep
        ] + weight * track.values[after, keep]
        reliability[target, keep] = np.minimum(
          track.reliability[before, keep], track.reliability[after, keep]
        )
        status[target, keep] = MEASURED
        continue
      radius = (
        receptive_field_sec / 2
        if method == "pool"
        else max(receptive_field_sec / 2, hop)
      )
      lower = np.searchsorted(times, center - radius - 1e-9)
      upper = np.searchsorted(times, center + radius + 1e-9, side="right")
      if not lower <= nearest < upper:
        continue
      keep = valid[lower:upper].copy()
      gaps = np.diff(times[lower:upper]) > 1.5 * hop
      anchor = nearest - lower
      if anchor:
        keep[:anchor] = np.logical_and.accumulate(
          (keep[:anchor] & ~gaps[:anchor, None])[::-1], axis=0
        )[::-1]
      if anchor + 1 < len(keep):
        keep[anchor + 1 :] = np.logical_and.accumulate(
          keep[anchor + 1 :] & ~gaps[anchor:, None], axis=0
        )
      keep &= valid[nearest]
      w = (
        np.ones((upper - lower, 1))
        if method == "pool"
        else (
          np.exp(-0.5 * ((times[lower:upper] - center) / max(radius / 2, 1e-9)) ** 2)[
            :, None
          ]
        )
      )
      mass = (w * keep).sum(axis=0)
      usable = mass > 0
      values[target, usable] = (w * np.where(keep, track.values[lower:upper], 0)).sum(
        axis=0
      )[usable] / mass[usable]
      # Evidence count is reflected in confidence, without inventing missing values.
      reliability[target, usable] = (w * keep * track.reliability[lower:upper]).sum(
        axis=0
      )[usable] / w.sum()
      status[target, usable] = MEASURED
  return Track(
    values,
    status,
    reliability,
    centers,
    frame_valid,
    track.groups,
    {
      **track.metadata,
      "alignment": method,
      "receptive_field_sec": receptive_field_sec,
      "alignment_seconds": perf_counter() - started,
    },
  )
