import pytest
from src.phase3d.weighting import effective_weights
from test_phase9_budget import sample


def test_independent_preserves_weak_boundary():
    w={'acoustic':.5,'acoustic_boundary':.02};s=sample()
    e=effective_weights(w,s,mode='independent',ratio=.25)
    assert e['acoustic']==pytest.approx(.25/4)
    assert e['acoustic_boundary']==.02
    assert e['acoustic']*4+e['acoustic_boundary']*10<=.25*2
    g=effective_weights(w,s,mode='global',ratio=.25)
    assert e['acoustic_boundary']>g['acoustic_boundary']


def test_disabled_and_unsupported_no_redistribution():
    w={'acoustic':.5,'acoustic_boundary':.02,'boundary':0.}
    s=sample();s['tasks']['acoustic_boundary']['status']='no_support';s['tasks']['boundary']={'status':'disabled','raw_norm':None}
    e=effective_weights(w,s,mode='independent',ratio=.25)
    assert e['acoustic']==pytest.approx(.25/4) and e['boundary']==0.
    s['tasks']['ctc']['status']='no_support'
    assert effective_weights(w,s,mode='independent',ratio=.25)==w
