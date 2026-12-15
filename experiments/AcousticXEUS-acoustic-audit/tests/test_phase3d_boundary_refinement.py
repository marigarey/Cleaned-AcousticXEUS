import numpy as np
from src.phase3d.boundary import BoundaryTeacherConfig
from src.phase3d.audit.refinement import candidates, score_events, metrics, choose, frame_counts, paired_intervals


def test_grid_deduplicates_baseline_and_keeps_width_fixed():
    base=BoundaryTeacherConfig()
    grid=candidates(base)
    assert len(grid)==48 and len(set(grid.values()))==48
    assert grid['baseline']==base
    assert all(c.target_width_sec==base.target_width_sec for c in grid.values())


def test_short_recovery_requires_both_endpoints():
    spans=[[dict(start_sec=a,end_sec=b,phone='a') for a,b in [(0,.1),(.1,.13),(.13,.3)]]]
    a=metrics(score_events(np.array([.1,.13]),spans,.02))
    b=metrics(score_events(np.array([.1]),spans,.02))
    assert a['short_recall']==1 and b['short_recall']==0
    assert a['f1']==1


def test_precision_floor_excludes_high_recall_candidate():
    counts={'baseline':np.array([8,2,12,0,8,10,1,1]),
            'bad':np.array([20,20,0,0,20,10,10,1]),
            'good':np.array([12,3,8,0,12,10,3,1])}
    assert choose(counts,.8)==('good','good')


def test_aligned_missing_predictions_not_false_positive():
    spans=[[dict(start_sec=0,end_sec=.1),dict(start_sec=.1,end_sec=.3)]]
    c=frame_counts(np.array([np.nan,.9,.9]),np.array([0,.1,1]),np.array([.1,.11,.2]),np.ones(3,bool),spans,.25)
    assert list(c)==[0,1,2,1,3]


def test_paired_identical_counts_have_zero_intervals():
    c=np.array([3,1,2,0,3,2,1,1]); clusters={}
    for name in ('baseline','best'):
        for t in (.01,.02,.04):
            for cluster in ('a','b'): clusters[name,cluster,t]=c
    rows=paired_intervals(clusters,['baseline','best'],50,7)
    assert len(rows)==6 and all(r['delta_pp']==r['ci95_low']==r['ci95_high']==0 for r in rows)
