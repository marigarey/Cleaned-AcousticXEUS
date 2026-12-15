from src.phase3d.experiments import ALL, MATRIX, select
from src.phase3d.evaluation import reconstruction_metrics
import numpy as np
import pytest


def test_all_six_single_groups_and_leave_one_out():
    single = [MATRIX[name].groups for name in ('D1','D2','D3','D11','D12','D13')]
    assert set(single) == {(group,) for group in ALL}
    for group in ALL:
        spec = select([f'D-minus-{group}'])[f'D-minus-{group}']
        assert spec.groups == tuple(g for g in ALL if g != group)
        assert not spec.articulatory and not spec.shuffle
        assert spec.boundary_supervision == 'none'


def test_reconstruction_metrics_ignore_invalid_nan_and_infinite_values():
    report = reconstruction_metrics(
        np.array([[3.], [np.nan], [100.], [np.inf]]),
        np.array([[1.], [0.], [np.nan], [0.]]),
        np.ones((4,1), dtype=bool), np.ones((4,1)), {'pitch':['f0']})
    assert report['features']['f0']['mae'] == pytest.approx(2.)
    assert report['valid_targets'] == 1
    assert report['reliability_support'] == 1
