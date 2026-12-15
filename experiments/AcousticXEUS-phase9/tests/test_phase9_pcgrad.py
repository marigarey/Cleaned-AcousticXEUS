import torch
from torch import nn
from src.phase3d.gradient_control import project_gradients,pcgrad_correction,apply_correction


def test_projection_removes_conflict_and_preserves_aligned():
    a=torch.tensor([1.,0.]);b=torch.tensor([-1.,1.])
    v={'ctc':a,'acoustic':b}
    projected,tested,count=project_gradients(v,mode='pcgrad',seed=3)
    assert tested==2 and count==2
    assert torch.dot(projected['ctc'],b)>=-1e-6
    assert torch.dot(projected['acoustic'],a)>=-1e-6
    anchored,_,count=project_gradients(v,mode='pcgrad_ctc')
    assert count==1 and torch.equal(anchored['ctc'],a)
    assert torch.equal(anchored['acoustic'],torch.tensor([0.,1.]))
    aligned,_,count=project_gradients({'ctc':a,'acoustic':a},mode='pcgrad')
    assert count==0 and torch.equal(aligned['ctc'],a)


def test_correction_preserves_private_head_and_accumulation():
    model=nn.Module();model.fusion=nn.Linear(2,1,bias=False);model.head=nn.Linear(1,1,bias=False)
    p=model.fusion.weight; h=model.head.weight
    ctc=p[0,0]+h.sum(); acoustic=-p[0,0]+p[0,1]+2*h.sum()
    losses=dict(ctc=ctc,acoustic=acoustic,ctc_targets=1,acoustic_targets=1,acoustic_reliability_support=1)
    correction, accounting=pcgrad_correction(model,losses,{'acoustic':1},mode='pcgrad_ctc',seed=3)
    assert accounting['pcgrad_pairs_projected']==1
    p.grad=torch.tensor([[3.,4.]])
    ((ctc+acoustic)/2).backward();apply_correction(correction,2)
    assert torch.allclose(p.grad,torch.tensor([[3.5,4.5]]))
    assert torch.allclose(h.grad,torch.tensor([[1.5]]))


def test_no_ctc_keeps_anchored_auxiliary_gradient():
    v={'acoustic':torch.tensor([1.,0.]),'acoustic_boundary':torch.tensor([-1.,1.])}
    out,_,count=project_gradients(v,mode='pcgrad_ctc')
    assert count==0 and all(torch.equal(out[k],x) for k,x in v.items())
