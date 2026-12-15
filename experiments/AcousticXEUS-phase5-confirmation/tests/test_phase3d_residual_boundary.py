import numpy as np
import pytest
import torch

from src.phase3d.boundary import BoundaryTeacherConfig
from src.phase3d.experiments import MATRIX, RESIDUAL_MATRIX, select
from src.phase3d.model import Phase3DModel
from src.phase3d.residual_boundary import (audit_training_support, initialize_refinement,
                                           refined_teacher)
from src.phase3d.targets import combine_boundary_targets


def test_opt_in_matrix():
    assert not set(MATRIX) & set(RESIDUAL_MATRIX)
    assert select(['E4'])['E4'].parameter_match
    assert select(['E5'])['E5'].boundary_supervision == 'combined'
    assert set(select()) == set(MATRIX)


def test_combined_agreement_and_historical_default():
    a=np.array([1,0,1,0,np.nan,np.nan,1],dtype=float)
    p=np.array([.8,.2,.1,.9,.7,.9,.9])
    r=np.array([1,1,1,1,1,.1,1]); mask=np.array([1,1,1,1,1,1,0],bool)
    old=combine_boundary_targets(a,p,r,frame_valid=mask)
    new=combine_boundary_targets(a,p,r,frame_valid=mask,allow_agreeing_overlap=True)
    assert np.array_equal(np.isfinite(old['acoustic_boundary']),[0,0,0,0,1,0,0])
    assert np.array_equal(np.isfinite(new['acoustic_boundary']),[1,1,0,0,1,0,0])
    np.testing.assert_equal(old['boundary'],new['boundary'])


def test_refined_config():
    base=BoundaryTeacherConfig(); new=refined_teacher(base).config
    assert (new.smoothing_sec,new.peak_threshold,new.target_width_sec)==(.01,.25,.02)
    assert base.peak_threshold==.35


def test_residual_identity_and_matched_initialization():
    a=Phase3DModel({'final':4},8,5,dropout=0)
    b=Phase3DModel({'final':4},8,5,dropout=0,boundary=True)
    x={'final':torch.randn(1,3,4)}; mask=torch.ones(1,3,dtype=torch.bool)
    a.eval(); before=a(x,mask)['ipa_logits']
    initialize_refinement(a,100,33); initialize_refinement(b,100,33)
    torch.testing.assert_close(a(x,mask)['ipa_logits'],before,rtol=0,atol=0)
    for x,y in zip(a.capacity.parameters(),b.capacity.parameters()): torch.testing.assert_close(x,y,rtol=0,atol=0)


def test_support_guard():
    item=dict(ctc_rejection=None,valid_mask=np.array([True,True]),targets=dict(boundary=np.array([1.,0.]),acoustic_boundary=np.array([.8,.2]),acoustic_boundary_reliability=np.array([1.,1.])))
    assert audit_training_support([item],combined=True)['overlap']==2
    item['targets']['acoustic_boundary'][:]=np.nan
    with pytest.raises(ValueError,match='No admitted'): audit_training_support([item],combined=True)
