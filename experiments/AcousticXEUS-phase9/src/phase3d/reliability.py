"""Frozen training-only reliability calibration for Phase 3D auxiliary targets."""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np


# Explicit names, separate from the historical default experiment matrix.
VARIANTS = {
    "D5-A": ("D5", "raw_absolute", "original"),
    "D5-C": ("D5", "feature_constant", "original"),
    "D5-I": ("D5", "feature_isotonic", "original"),
    "D7-R": ("D7", "raw", "refined"),
    "D8-R": ("D8", "raw", "refined"),
    "D9-R": ("D9", "raw", "refined"),
}


def modes(name):
    return VARIANTS.get(name, (name, "raw", "original"))[1:]


def checked_bytes(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Frozen supervision artifact checksum mismatch: {path}")
    return data


class ReliabilityMap:
    def __init__(self, data, names, minimum_support=100):
        self.names = tuple(names)
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("Unique acoustic feature names required")
        rows = {}
        for row in csv.DictReader(data.decode("utf-8").splitlines()):
            if row["condition"] != "pooled":
                continue
            key = row["feature"], int(row["confidence_bin"])
            if key in rows or key[1] not in range(5):
                raise ValueError(f"Invalid or duplicate pooled bin: {key}")
            p, c = float(row["probability"]), float(row["feature_constant"])
            n, s = int(row["training_count"]), int(row["training_successes"])
            if not (0 <= p <= 1 and 0 <= c <= 1 and 0 <= s <= n):
                raise ValueError(f"Invalid reliability probability or support: {key}")
            rows[key] = (p, c, n, s)
        probabilities, constants = [], []
        for name in self.names:
            if any((name, b) not in rows for b in range(5)):
                raise ValueError(f"Missing pooled feature calibration: {name}")
            values = np.asarray([rows[name, b] for b in range(5)])
            if (values[:, 2].sum() < minimum_support
                    or np.any(np.diff(values[:, 0]) < -1e-12)
                    or not np.allclose(values[:, 1], values[0, 1], rtol=0, atol=1e-12)):
                raise ValueError(f"Invalid pooled feature calibration: {name}")
            expected = (values[:, 3].sum() + .5) / (values[:, 2].sum() + 1)
            if not np.isclose(values[0, 1], expected, rtol=0, atol=1e-10):
                raise ValueError(f"Feature constant differs from training counts: {name}")
            probabilities.append(values[:, 0])
            constants.append(values[0, 1])
        self.probabilities = np.asarray(probabilities, dtype=np.float32)
        self.constants = np.asarray(constants, dtype=np.float32)

    def apply(self, confidence, valid, names, mode):
        confidence, valid = np.asarray(confidence), np.asarray(valid, dtype=bool)
        if (tuple(names) != self.names or confidence.shape != valid.shape
                or confidence.ndim != 2 or confidence.shape[1] != len(self.names)):
            raise ValueError("Calibration feature schema or geometry differs")
        keep = valid & np.isfinite(confidence)
        if mode == "feature_constant":
            result = np.broadcast_to(self.constants, confidence.shape)
        elif mode == "feature_isotonic":
            bins = np.minimum((np.clip(np.where(keep, confidence, 0), 0, 1)*5).astype(int), 4)
            result = self.probabilities[np.arange(len(self.names))[None, :], bins]
        else:
            raise ValueError(f"Unknown calibration mode: {mode}")
        return np.where(keep, result, 0).astype(np.float32)


def refined_config(data, baseline):
    """Only admit the training-selected best-F1 teacher and matched baseline."""
    from .boundary import BoundaryTeacherConfig

    selected = json.loads(data)
    configs = selected["configs"]
    if configs["baseline"] != asdict(baseline):
        raise ValueError("Refinement artifact baseline differs from workflow")
    expected = replace(baseline, smoothing_sec=.010, peak_threshold=.25)
    refined = BoundaryTeacherConfig(**configs["best_f1"])
    if refined != expected or not refined.peak_selection:
        raise ValueError("Unexpected frozen best-F1 boundary configuration")
    return refined


def load_supervision(settings, names, groups, baseline):
    """Return optional immutable inputs; no historical arm requires artifacts."""
    requested = [modes(name) for name in names]
    mapping = refined = None
    provenance = {}
    if any(mode.startswith("feature_") for mode, _ in requested):
        data = checked_bytes(settings["reliability_map"], settings["reliability_sha256"])
        mapping = ReliabilityMap(data, [n for group in groups.values() for n in group])
        provenance["reliability_sha256"] = settings["reliability_sha256"]
    if any(teacher == "refined" for _, teacher in requested):
        data = checked_bytes(settings["boundary_config"], settings["boundary_sha256"])
        refined = refined_config(data, baseline)
        provenance["boundary_sha256"] = settings["boundary_sha256"]
    return mapping, refined, provenance


def feature_average(per_feature_sum, support, counts, absolute=False):
    """Calibrated arms divide by measured count, not by confidence mass.

    This preserves absolute reliability attenuation; a raw-absolute control
    isolates the change in normalization from the calibration itself.
    """
    import torch

    denominator = counts if absolute else support
    supported = denominator > 0
    return per_feature_sum / denominator.clamp_min(torch.finfo(per_feature_sum.dtype).eps), supported
