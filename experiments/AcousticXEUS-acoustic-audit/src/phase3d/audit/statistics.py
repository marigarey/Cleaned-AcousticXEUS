"""Missingness-aware descriptive statistics with bounded frame sampling."""
import numpy as np
from scipy.stats import rankdata


def observed(track):
    return track.valid & np.isfinite(track.values)


class Coverage:
    def __init__(self):
        self.data = {}

    def add(self, key, track, frames):
        valid = observed(track)[frames]
        rel = track.reliability[frames]
        support = valid & np.isfinite(rel)
        values = np.stack([np.full(valid.shape[1], len(valid)), valid.sum(0),
                           support.sum(0), np.where(support, np.clip(rel, 0, 1), 0).sum(0)])
        if key not in self.data:
            self.data[key] = values
        else:
            self.data[key] += values

    def rows(self, names, groups):
        for key, array in sorted(self.data.items()):
            for name, group, (total, valid, supported, reliability) in zip(names, groups, array.T):
                yield dict(partition=key[0], category=key[1], group=group, feature=name,
                           frames=int(total), measured=int(valid), reliability_frames=int(supported),
                           availability=float(valid/total) if total else None,
                           mean_reliability=float(reliability/supported) if supported else None)


class Sample:
    def __init__(self, limit, seed):
        self.limit = limit
        self.rng = np.random.default_rng(seed)
        self.keys = np.empty(0)
        self.values = None

    def add(self, values):
        keys = np.r_[self.keys, self.rng.random(len(values))]
        values = values if self.values is None else np.concatenate([self.values, values])
        take = np.argpartition(keys, self.limit-1)[:self.limit] if len(keys) > self.limit else np.arange(len(keys))
        self.keys, self.values = keys[take], values[take]


def correlations(values, names, groups, minimum=30):
    rows, matrix = [], np.full((len(names), len(names)), np.nan)
    for i, left in enumerate(names):
        for j in range(i, len(names)):
            keep = np.isfinite(values[:, i]) & np.isfinite(values[:, j])
            a, b = values[keep, i], values[keep, j]
            p = s = None
            if len(a) >= minimum and np.ptp(a) > 0 and np.ptp(b) > 0:
                p = float(np.corrcoef(a, b)[0, 1]); s = float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
                matrix[i, j] = matrix[j, i] = p
            rows.append(dict(left=left, right=names[j], left_group=groups[i], right_group=groups[j],
                             paired_frames=len(a), pearson=p, spearman=s))
    return rows, matrix


def pca(values, names):
    # Complete-case PCA only; do not silently impute missing acoustic measurements.
    complete = values[np.isfinite(values).all(1)]
    result = {'sampled_frames': len(values), 'complete_frames': len(complete), 'features': names}
    if len(complete) < 30:
        return {**result, 'status': 'insufficient_complete_cases'}
    sd = complete.std(0); keep = sd > 0
    if not keep.any():
        return {**result, 'status': 'constant_features'}
    z = (complete[:, keep] - complete[:, keep].mean(0)) / sd[keep]
    eig = np.linalg.svd(z, compute_uv=False)**2
    share = eig / eig.sum(); positive = share[share > 0]
    return {**result, 'status': 'ok', 'nonconstant_features': int(keep.sum()),
            'explained_variance_ratio': share.tolist(), 'effective_rank': float(np.exp(-np.sum(positive*np.log(positive)))),
            'components_90_percent': int(np.searchsorted(np.cumsum(share), .9)+1)}
