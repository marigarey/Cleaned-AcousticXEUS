import hashlib
import io
import csv
import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from src.phase3d.reliability import (ReliabilityMap, checked_bytes, feature_average,
                                     modes, load_supervision, refined_config)


def fixture_map():
    stream = io.StringIO()
    fields = ['condition','feature','confidence_bin','probability','feature_constant',
              'training_count','training_successes']
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for feature, successes, probabilities in [('a', 20, [.1,.15,.2,.25,.3]),
                                              ('b', 80, [.5,.7,.8,.9,.95])]:
        for b,p in enumerate(probabilities):
            writer.writerow(dict(condition='pooled',feature=feature,confidence_bin=b,
                                 probability=p,feature_constant=(5*successes+.5)/501,
                                 training_count=100,training_successes=successes))
    return stream.getvalue().encode()


def test_feature_bins_and_masks():
    m = ReliabilityMap(fixture_map(), ['a','b'])
    conf = np.array([[0.,1.],[.4,.6],[np.nan,.2],[.8,.5]])
    valid = np.ones_like(conf,bool); valid[3,0]=False
    actual = m.apply(conf,valid,['a','b'],'feature_isotonic')
    np.testing.assert_allclose(actual, [[.1,.95],[.2,.9],[0,.7],[0,.8]])
    constant = m.apply(conf,valid,['a','b'],'feature_constant')
    np.testing.assert_allclose(constant[:2],np.broadcast_to(m.constants,(2,2)))
    assert constant[2,0]==constant[3,0]==0


def test_schema_and_missing_maps_rejected():
    with pytest.raises(ValueError,match='Missing pooled'):
        ReliabilityMap(fixture_map(),['a','unknown'])
    m=ReliabilityMap(fixture_map(),['a','b'])
    with pytest.raises(ValueError,match='schema'):
        m.apply(np.ones((1,2)),np.ones((1,2),bool),['b','a'],'feature_constant')
    with pytest.raises(ValueError,match='Invalid or duplicate'):
        ReliabilityMap(fixture_map()+fixture_map().splitlines()[1]+b'\n',['a','b'])


def test_nonmonotonic_and_counts_rejected():
    data=fixture_map().replace(b',1,0.15,',b',1,0.01,')
    with pytest.raises(ValueError,match='Invalid pooled'):
        ReliabilityMap(data,['a','b'])
    with pytest.raises(ValueError,match='Feature constant'):
        ReliabilityMap(fixture_map().replace(b'100,20',b'100,21'),['a','b'])


def test_checksum_and_raw_compatibility(tmp_path):
    path=tmp_path/'map.csv'; path.write_bytes(fixture_map())
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert checked_bytes(path,digest)==fixture_map()
    with pytest.raises(ValueError,match='checksum'):
        checked_bytes(path,'0'*64)
    assert load_supervision({},['D0','D5','D7'],{},None)==(None,None,{})
    assert modes('D5')==('raw','original')


def test_absolute_weighting_does_not_cancel_and_raw_is_unchanged():
    x=torch.tensor([2.,2.],requires_grad=True)
    weights=torch.tensor([.25,.75]); counts=torch.ones(2)
    sums=x.square()*weights
    raw,supported=feature_average(sums,weights,counts)
    torch.testing.assert_close(raw,x.square())
    absolute,_=feature_average(sums,weights,counts,True)
    absolute.mean().backward()
    torch.testing.assert_close(x.grad,torch.tensor([.5,1.5]))
    assert supported.all()


def test_empty_support_has_finite_zero_gradient():
    x=torch.tensor([1.,2.],requires_grad=True)
    zero=torch.zeros(2)
    v,s=feature_average(x*zero,zero,zero,True)
    assert not s.any() and torch.isfinite(v).all()
    v.sum().backward(); assert x.grad.count_nonzero()==0


def test_actual_loss_and_historical_default():
    from src.phase3d.losses import AcousticReconstructionLoss
    group={'pitch':['a','b']}; x=torch.ones((1,1,2),requires_grad=True)
    y=torch.zeros_like(x); valid=torch.ones_like(x,dtype=torch.bool)
    confidence=torch.tensor([[[.25,.75]]])
    raw=AcousticReconstructionLoss(group)({'pitch':x},y,valid,confidence)
    assert raw['loss'].item()==pytest.approx(.5)
    new=AcousticReconstructionLoss(group,absolute_reliability=True)({'pitch':x},y,valid,confidence)
    assert new['loss'].item()==pytest.approx(.25)
    new['loss'].backward(); torch.testing.assert_close(x.grad,confidence/2)
    valid[...,0]=False; x.grad=None
    new=AcousticReconstructionLoss(group,absolute_reliability=True)({'pitch':x},y,valid,confidence)
    new['loss'].backward(); assert x.grad[...,0].item()==0


def test_frozen_teacher_and_matrix():
    from src.phase3d.boundary import BoundaryTeacherConfig
    from src.phase3d.experiments import MATRIX, select
    base=BoundaryTeacherConfig(); refined=replace(base,smoothing_sec=.010,peak_threshold=.25)
    data=json.dumps({'configs':{'baseline':asdict(base),'best_f1':asdict(refined)}}).encode()
    assert refined_config(data,base)==refined
    with pytest.raises(ValueError,match='Unexpected'):
        refined_config(json.dumps({'configs':{'baseline':asdict(base),'best_f1':asdict(base)}}).encode(),base)
    assert 'D5-I' not in MATRIX
    assert select(['D5-I'])['D5-I']==MATRIX['D5']
    assert select(['D8-R'])['D8-R']==MATRIX['D8']
