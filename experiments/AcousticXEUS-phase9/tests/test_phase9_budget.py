import pytest
from src.phase3d.weighting import effective_weights


def sample(ctc=2.,acoustic=4.,boundary=10.):
    return {'tasks':{'ctc':{'status':'ok','raw_norm':ctc},
        'acoustic':{'status':'ok','raw_norm':acoustic},
        'acoustic_boundary':{'status':'ok','raw_norm':boundary}}}


@pytest.mark.parametrize('ratio',[.1,.25,.5,.75,1.])
def test_global_budget(ratio):
    w={'acoustic':.5,'acoustic_boundary':.02};s=sample()
    e=effective_weights(w,s,mode='global',ratio=ratio)
    assert e['acoustic']*4+e['acoustic_boundary']*10 <= ratio*2+1e-12
    assert all(0<=e[k]<=w[k] for k in w)
    assert e['acoustic']/w['acoustic']==pytest.approx(e['acoustic_boundary']/w['acoustic_boundary'])


def test_aux_only_and_nonfinite():
    w={'acoustic':.5,'acoustic_boundary':.02};s=sample()
    s['tasks']['ctc']['status']='no_support'
    assert effective_weights(w,s,mode='global',ratio=.25)==w
    s['tasks']['acoustic']['status']='nonfinite_gradient'
    with pytest.raises(RuntimeError):effective_weights(w,s,mode='global',ratio=.25)
