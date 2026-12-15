import csv

import numpy as np
import pytest

from src.phase3d.audit.compression_calibration import (
    basis, compress, isotonic, masked_scores, read_stability, standardize, variants,
)


def test_standardization_is_training_only_and_masks_unseen():
    train = np.array([[0., np.nan], [2., np.nan]])
    test = np.array([[100., 4.]])
    a, am, b, bm, mean, scale = standardize(train, test)
    np.testing.assert_allclose(mean, [1., 0.])
    np.testing.assert_allclose(scale, [1., 1.])
    np.testing.assert_allclose(a[:, 0], [-1, 1])
    assert b[0, 0] == 10 and b[0, 1] == 0 and not bm[0, 1]


def test_masked_projection_ignores_unobserved_values():
    x = np.array([[2., 99.], [2., -99.], [8., 9.]])
    mask = np.array([[True, False], [True, False], [False, False]])
    scores = masked_scores(x, mask, np.zeros(2), np.ones((2, 1))/np.sqrt(2))
    assert scores[0, 0] == scores[1, 0]
    assert scores[2, 0] == 0


@pytest.mark.parametrize('method', ['pca', 'masked', 'selection'])
def test_compression_fit_independent_of_test(method):
    rng = np.random.default_rng(4)
    a = rng.normal(size=(50, 6)); am = rng.random(a.shape) > .2; a[~am] = 0
    b = rng.normal(size=(20, 6)); bm = rng.random(b.shape) > .2; b[~bm] = 0
    p = compress(a, am, b, bm, np.arange(6), 3, method)
    q = compress(a, am, b*100, bm, np.arange(6), 3, method)
    np.testing.assert_allclose(p[0], q[0])
    assert p[3] == q[3] and p[1].shape == (20, 3)
    assert p[2].shape == b.shape and np.isfinite(p[2]).all()


def test_isotonic_weighted_pooling_and_empty_bins():
    p = isotonic([8, 0, 2, 0, 9], [10, 0, 10, 0, 10])
    np.testing.assert_allclose(p, [.5, .5, .5, .7, .9])
    with pytest.raises(ValueError):
        isotonic([0], [0])


def test_stability_uses_baseline_not_paired_denominator(tmp_path):
    p = tmp_path/'data.csv'
    fields = ['partition','language','condition','feature','confidence_bin','baseline_measured','paired','stable_fraction','mean_confidence']
    with p.open('w', newline='') as f:
        w = csv.writer(f); w.writerow(fields); w.writerow(['training','abc','noise15','f0',4,100,80,.6,.95])
    rows = read_stability(p)
    assert rows[0]['s'] == 60 and rows[0]['n'] == 100


def test_variant_dimensions():
    groups = {g:[f'{g}{i}' for i in range(n)] for g,n in [('pitch',7),('formants',26),('energy',8),('spectral',12),('harmonicity',2),('temporal',5)]}
    arms=variants(groups)
    assert sum(x[2] for x in arms['group_masked32'][1]) == 32
    assert sum(x[2] for x in arms['joint_pca23'][1]) == 23
