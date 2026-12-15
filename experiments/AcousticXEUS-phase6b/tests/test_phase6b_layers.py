import itertools
import numpy as np
import torch
from scipy.special import log_softmax, logsumexp
from scripts.phase6b_layers import LayerHead, candidate_score, train_head


def test_uniform_and_learned_initial_equivalence():
    x=torch.randn(6,2,4)
    torch.manual_seed(3); a=LayerHead(('12','final'),4,3,'uniform')
    torch.manual_seed(3); b=LayerHead(('12','final'),4,3,'learned')
    torch.testing.assert_close(a(x),b(x))
    b(x).square().sum().backward()
    assert b.weight.grad is not None and b.weight.grad.abs().sum()>0


def test_dynamic_gate_gradient():
    m=LayerHead(('12','final'),4,3,'dynamic')
    m(torch.randn(7,2,4)).square().sum().backward()
    assert m.gate.weight.grad.abs().sum()>0


def test_exact_candidate_probability_repeated_phone():
    x=np.array([[0.,1.,2.],[2.,1.,0.],[0.,1.,2.],[1.,2.,0.]])
    lp=log_softmax(x,axis=-1)
    scores=[]
    for path in itertools.product(range(3),repeat=len(x)):
        seq=tuple(k for i,k in enumerate(path) if k and (i==0 or k!=path[i-1]))
        if seq==(2,2): scores.append(sum(lp[i,k] for i,k in enumerate(path)))
    assert np.isclose(candidate_score(x,(2,2),0),logsumexp(scores)/len(x))
    assert np.isclose(candidate_score(x,(),0),lp[:,0].mean())


def test_training_smoke():
    torch.manual_seed(5)
    m=LayerHead(('12','final'),4,3,'learned')
    x=np.random.default_rng(3).normal(size=(6,2,4)).astype(np.float32)
    old=m.out.weight.detach().clone()
    losses=train_head(m,[{'utt_id':'x'}],lambda uid,layers:x,{'x':[1,2]},0,2,3,'cpu')
    assert len(losses)==2 and np.isfinite(losses).all()
    assert not torch.equal(old,m.out.weight)
