import numpy as np
from src.phase3d.audit.concurrent import probe_fit, probe_score, representation, perturb


def test_probe_and_unseen_labels():
    x=np.array([[-2.],[-1.],[1.],[2.]])
    model=probe_fit(x,np.array(['a','a','b','b']),ridge=.01)
    result=probe_score(model,np.array([[-2.],[2.],[0.]]),np.array(['a','b','c']))
    assert result['accuracy']==1 and result['supported']==2 and result['total']==3


def test_missingness_and_training_only_scaling():
    x=np.array([[1.,np.nan],[3.,np.nan]])
    z,w=representation(x,np.array([[5.,100.]]),'values+missingness')
    np.testing.assert_allclose(z[:,0],[-1,1]); assert w[0,0]==3
    assert z[0,3]==0 and w[0,3]==1


def test_perturbations_preserve_length_and_are_reproducible():
    x=np.sin(np.arange(1601)*.1)
    for c in ('clean','gain','noise15','reverb','resample','lowpass'):
        a=perturb(x,c,np.random.default_rng(3)); b=perturb(x,c,np.random.default_rng(3))
        assert a.shape==x.shape and np.isfinite(a).all()
        np.testing.assert_array_equal(a,b)


def test_mutual_information_constant_and_separable():
    from src.phase3d.audit.concurrent import mutual_information
    y=np.repeat(['a','b'],40)
    assert mutual_information(np.zeros(80),y)[0]==0
    assert np.isclose(mutual_information(np.arange(80),y)[0],1)
