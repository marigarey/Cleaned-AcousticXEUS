import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from phase9_gradient_analysis import analyze,all_batch_accounting


def test_sampled_attenuation_and_conflict():
    sample={'tasks':{'ctc':{'status':'ok','raw_norm':2.,'weight':1.},
        'acoustic':{'status':'ok','raw_norm':4.,'weight':.1,'base_weight':.5,'weighted_to_ctc_ratio':.2},
        'acoustic_boundary':{'status':'ok','raw_norm':5.,'weight':.02,'base_weight':.02,'weighted_to_ctc_ratio':.05}},
        'cosines':{'ctc__acoustic':-.5,'ctc__acoustic_boundary':.1,'acoustic__acoustic_boundary':None}}
    r=analyze([sample],.25)
    assert r['tasks']['acoustic']['attenuated']==1
    assert r['tasks']['acoustic_boundary']['attenuated']==0
    assert r['pairs']['ctc__acoustic']['negative_fraction']==1
    assert r['pairs']['acoustic__acoustic_boundary']['negative_fraction'] is None
    assert r['above_budget']==1
    assert r['effective_budget_ratio']['mean']==.25
    assert r['counterfactual_budgets']['0.25']['above_budget']==1


def test_all_batch_accounting():
    data=[{'target_accounting':{'adaptive_microbatches':4,'adaptive_attenuated_batches':2,'adaptive_weight_sum__acoustic':1.5,'ctc_targets':100}}]
    r=all_batch_accounting(data)
    assert r['adaptive_attenuated_fraction']==.5
    assert r['mean_effective_weights']['acoustic']==.375
    assert 'ctc_targets' not in r
