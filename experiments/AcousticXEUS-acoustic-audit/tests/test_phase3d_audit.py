import numpy as np
from src.phase3d.audit.statistics import Sample, correlations, pca
from src.phase3d.audit.boundaries import match, verified_spans


def test_sample_is_bounded_and_reproducible():
    a,b=Sample(30,7),Sample(30,7)
    for s in (a,b):
        s.add(np.arange(100).reshape(50,2)); s.add(np.arange(100,200).reshape(50,2))
    assert a.values.shape==(30,2)
    np.testing.assert_array_equal(a.values,b.values)


def test_missing_pairs_and_pca():
    x=np.arange(50,dtype=float); y=x.copy(); y[:10]=np.nan
    rows,m=correlations(np.column_stack([x,y]),['x','y'],['a','b'])
    assert rows[1]['paired_frames']==40 and np.isclose(m[0,1],1)
    assert pca(np.column_stack([x,y]),['x','y'])['complete_frames']==40
    assert pca(np.full((50,2),np.nan),['x','y'])['status']=='insufficient_complete_cases'


def test_event_matching_one_to_one():
    assert match([.10,.11],[.10],.02)[:3]==(1,1,0)
    assert match([.1],[.2],.02)[:3]==(0,1,1)


def test_verified_spans_do_not_bridge_unknowns():
    intervals=[dict(start_sec=0,end_sec=.1,phone='a'),dict(start_sec=.1,end_sec=.2,kind='unknown'),dict(start_sec=.2,end_sec=.3,phone='b')]
    assert [len(s) for s in verified_spans(intervals)]==[1,1]
