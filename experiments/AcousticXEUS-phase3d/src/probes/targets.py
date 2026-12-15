"""Target masking utilities that never fill unknown acoustic/articulatory values."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.evaluation.articulatory_errors import describe_phone

REGRESSION = (
  "f0_hz",
  "f1_hz",
  "f2_hz",
  "f3_hz",
  "f4_hz",
  "intensity_dbfs",
  "rms_energy",
  "hnr_db",
  "spectral_centroid_hz",
  "spectral_flux",
  "phone_duration_sec",
)
VOWEL_FORMANTS = tuple(f"f{i}_reliable_vowel_hz" for i in range(1, 5))
CLASSIFICATION = (
  "phone_identity",
  "manner",
  "place",
  "voicing",
  "nasality",
  "aspiration",
  "vowel_height",
  "vowel_backness",
  "vowel_rounding",
  "boundary",
)
ACOUSTIC_COLUMNS = (
  "f0_hz",
  "f1_hz",
  "f2_hz",
  "f3_hz",
  "f4_hz",
  "intensity_dbfs",
  "rms_energy",
  "hnr_db",
  "spectral_centroid_hz",
  "spectral_flux",
  "spectral_bandwidth_hz",
  "spectral_slope",
  "zero_crossing_rate",
)


@lru_cache(maxsize=4096)
def phonetic_targets(phone: str) -> dict:
  features = describe_phone(phone)
  if features.get("manner") == "vowel":
    features = {**features, "place": None, "aspiration": None}
  return {**features, "phone_identity": phone}


def acoustic_columns(archive: dict) -> np.ndarray:
  return np.column_stack(
    [
      archive["formants_hz"][:, int(name[1]) - 1]
      if name in {"f1_hz", "f2_hz", "f3_hz", "f4_hz"}
      else archive[name]
      for name in ACOUSTIC_COLUMNS
    ]
  ).astype(np.float32)


def acoustic_baseline_columns(target: str) -> list[int]:
  """Exclude the measured target and related deterministic feature families."""
  excluded = {target}
  if target in {"intensity_dbfs", "rms_energy"}:
    excluded.update(("intensity_dbfs", "rms_energy"))
  if target in {"f0_hz", "hnr_db"}:
    excluded.update(("f0_hz", "hnr_db"))
  if target in (*VOWEL_FORMANTS, "f1_hz", "f2_hz", "f3_hz", "f4_hz"):
    excluded.update(("f1_hz", "f2_hz", "f3_hz", "f4_hz"))
  if target in {"spectral_centroid_hz", "spectral_flux"}:
    excluded.update(
      (
        "spectral_centroid_hz",
        "spectral_flux",
        "spectral_bandwidth_hz",
        "spectral_slope",
      )
    )
  return [index for index, name in enumerate(ACOUSTIC_COLUMNS) if name not in excluded]


def valid_target_mask(
  targets: np.ndarray, *, missing_label: object | None = None
) -> np.ndarray:
  values = np.asarray(targets)
  if values.dtype.kind in "fc":
    return np.isfinite(values).all(axis=1) if values.ndim > 1 else np.isfinite(values)
  mask = np.asarray(
    [value is not None and value != missing_label for value in values], dtype=bool
  )
  return mask
