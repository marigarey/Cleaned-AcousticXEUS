import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('followup', Path(__file__).parents[1] / 'scripts/phase3d_phonetic_followup.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def row(uid, cluster, errors, fed, phones=10):
    return dict(utt_id=uid, recording_cluster=cluster, reference_tokens=['a']*phones,
                reference_phone_count=phones, language='x', cohort='full', errors=errors, fed=fed)


def test_cluster_ratio_and_reproducibility():
    left = [row('a','1',1,1),row('b','1',1,1),row('c','2',2,2,20)]
    right = [row('a','1',2,2),row('b','1',2,2),row('c','2',4,4,20)]
    result = m.bootstrap(left,right,'per',200,33)
    assert result['difference'] == -10
    assert result['clusters'] == 2
    assert result['ci95_low'] == result['ci95_high'] == -10
    assert result == m.bootstrap(left,right,'per',200,33)


def test_missing_feature_support_and_single_cluster():
    left = [row('a','1',1,None),row('b','2',1,0.5)]
    right = [row('a','1',2,1),row('b','2',2,1)]
    result = m.bootstrap(left,right,'pfer',100,1)
    assert result['matched_utterances'] == 1
    assert result['difference'] == -5
    assert result['ci95_low'] is None


def test_mismatched_cluster_rejected():
    with pytest.raises(ValueError,match='recording_cluster'):
        m.matched([row('a','1',1,1)],[row('a','2',1,1)])


def test_duplicate_ids_rejected():
    a = row('a','1',1,1)
    with pytest.raises(ValueError,match='duplicate'):
        m.matched([a,a],[a])
