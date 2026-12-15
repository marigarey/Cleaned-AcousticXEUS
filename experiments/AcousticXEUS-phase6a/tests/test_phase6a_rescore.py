import pytest
from scripts.phase6a_rescore import distance, run


def row(i, split):
    return dict(utt_id=str(i),dataset='d',speaker_id=str(i),split=split,reference=['a'],candidates=[dict(phones=['b'],scores={'ctc':0,'duration':0}),dict(phones=['a'],scores={'ctc':0,'duration':1})])


def test_rescore():
    result=run([row(1,'fit'),row(2,'fit')],[row(3,'dev'),row(4,'dev')],['ctc'],['duration'],1,42,20)
    assert result['metrics']['neural_acoustic']['per']==0
    assert result['metrics']['neural']['per']==1
    assert result['metrics']['oracle']['per']==0
    assert distance(['a','b'],['a','c','d'])==2


def test_leakage():
    with pytest.raises(ValueError):
        run([row(1,'fit')],[row(1,'dev')],['ctc'],['duration'],1,42,20)
