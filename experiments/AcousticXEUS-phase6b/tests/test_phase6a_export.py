import itertools
import json
import sys
import types

import numpy as np
import pytest
from scipy.special import log_softmax, logsumexp

from scripts.phase6a_export import AcousticModel, alignment, candidate_row, components, main, sha


def collapse(path):
    return tuple(k for i,k in enumerate(path) if k and (i==0 or path[i-1]!=k))


@pytest.mark.parametrize('seq', [(), (1,), (1,1), (1,2), (2,1,2)])
def test_exact_ctc(seq):
    lp = log_softmax(np.random.default_rng(42).normal(size=(4,3)),axis=1)
    paths = [p for p in itertools.product(range(3),repeat=4) if collapse(p)==seq]
    scores = [sum(lp[t,k] for t,k in enumerate(p)) for p in paths]
    marginal, state = alignment(lp,seq,0)
    assert marginal == pytest.approx(logsumexp(scores))
    emitted = tuple(0 if s%2==0 else seq[s//2] for s in state)
    assert collapse(emitted)==seq
    assert sum(lp[t,k] for t,k in enumerate(emitted))==pytest.approx(max(scores))


def test_impossible():
    with pytest.raises(ValueError,match='Impossible'):
        alignment(np.zeros((2,3)),(1,1),0)


def test_transitive_components():
    rows=[dict(utt_id='a',recording_cluster='x',speaker_id='a',speaker_reliable=True),dict(utt_id='b',recording_cluster='x',speaker_id='b',speaker_reliable=True),dict(utt_id='c',recording_cluster='z',speaker_id='b',speaker_reliable=True)]
    assert len(set(components(rows).values()))==1


def test_candidate_reference_independence():
    model=AcousticModel([(1,np.array([1.]),0.),(2,np.array([-1.]),0.)])
    r=dict(utt_id='u',reference=['a'])
    arrays=(np.array([[0.,3.,1.],[3.,0.,0.]]),np.array([[1.],[-1.]]))
    def beam(*args): return [(1,),(2,),()]
    a=candidate_row(r,arrays,('blank','a','b'),0,beam,model,'g','dev',1,16,16)
    b=candidate_row(dict(r,reference=['b']),arrays,('blank','a','b'),0,beam,model,'g','dev',1,16,16)
    assert a['candidates']==b['candidates']
    assert a['candidates'][0]['phones']==['a']
    assert len(a['candidates'])==3


def test_end_to_end(tmp_path,monkeypatch):
    def dump(path,obj): path.write_text(json.dumps(obj))
    hist=tmp_path/'hist'; hist.mkdir()
    root=tmp_path/'phase5'; root.mkdir(); shards=root/'local_shards'; shards.mkdir()
    out=tmp_path/'out'
    records=[dict(utt_id=str(i),partition='training' if i<4 else 'development',cohort='full_utterance',recording_cluster=str(i),reference=['a']) for i in range(6)]
    dump(hist/'prepare.json',dict(records=records))
    dump(hist/'extract.json',dict(codec=dict(vocabulary=['blank','a','b'],blank_id=0)))
    dump(hist/'evaluate.json',dict(partition='development',primary_greedy_results={'D7':{'rows':[dict(utt_id=str(i),reference_phone_count=1,errors=0) for i in (4,5)]}}))
    dump(root/'identity.json',dict(run=str(hist),baseline='D7',settings=dict(beam='16',prune='16'),training=4,development=2))
    dump(root/'splits.json',dict(calibration=['4'],evaluation=['5']))
    dump(root/'recoverability.json',dict(greedy=dict(phones=2,per=0.),greedy_plus_beam_oracle=dict(phones=2,per=0.)))
    for i,r in enumerate(records):
        path=shards/f'{i:06d}.npz'; np.savez(path,base=np.array([[0.,3.,1.],[3.,0.,0.]]),acoustic=np.array([[1.],[-1.]]))
        dump(path.with_suffix('.json'),dict(id=r['utt_id'],sha256=sha(path)))
    for name,attrs in [('scripts.phase5_recognition',dict(nbest=lambda *args:[(1,),(2,)])),('scripts.phase5_support',dict(split_dev=lambda rs,seed:(rs[:2],rs[2:]))),('src.phase3.training',dict(ctc_target=lambda *args:([1],None)))]:
        module=types.ModuleType(name)
        for k,v in attrs.items(): setattr(module,k,v)
        monkeypatch.setitem(sys.modules,name,module)
    monkeypatch.setattr(sys,'argv',['export','--phase5',str(root),'--output',str(out),'--repetitions','10'])
    main()
    report=json.loads((out/'report.json').read_text())
    assert report['historical_full_development']['utterances']==2
    assert report['evaluation_subset']['utterances']==1
    assert len((out/'fit.jsonl').read_text().splitlines())==2
    assert len((out/'dev.jsonl').read_text().splitlines())==1
