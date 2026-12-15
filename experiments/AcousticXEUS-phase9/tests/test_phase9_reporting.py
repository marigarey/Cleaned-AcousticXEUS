import csv
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_common_cohort_reporting(tmp_path,monkeypatch):
    import phase9_experiments as m
    from phase9_suite import U5
    import src.evaluation.required_metrics as req
    import src.phase3c.evaluation as evaluation
    # Reuse real report/coverage/paired code; synthetic rows are already scored.
    def result(name):
        rows=[]
        for i in range(2):
            unsupported=name=='X' and i==1
            rows.append(dict(utt_id=str(i),recording_cluster=str(i),reference_tokens=['a'],
                hypothesis_tokens=['a'],reference_phone_count=1,substitutions=0,insertions=0,deletions=0,
                errors=0,per=0.,fed=None if unsupported else 0.,pfer=None if unsupported else 0.,
                substitution_rate=0.,insertion_rate=0.,deletion_rate=0.,unsupported_ipa=['?'] if unsupported else []))
        return {'rows':rows,'summary':evaluation.summarize(rows)}
    reports={'evaluate':dict(partition='development',protected_evaluation_explicitly_enabled=False,
        primary_greedy_results={n:result(n) for n in ['U5','X']},decoder_calibrated_results={}),
        'train':{'experiments':{n:dict(optimizer_steps=1,trainable_parameters=2,best_epoch=1) for n in ['U5','X']}},
        'readiness':{'experiments':{}},'calibrate':{'experiments':{n:dict(selected=dict(decoder='greedy',blank_bias=0,temperature=1)) for n in ['U5','X']}}}
    monkeypatch.setattr(m,'check_receipt',lambda run,stage:reports[stage])
    monkeypatch.setattr(m,'verify_controls',lambda *args:None)
    monkeypatch.setattr(req,'ensure_phonetic_metrics',lambda x:x)
    got=m.report(tmp_path,tmp_path,{'U5':U5,'X':U5},[('X','U5')])
    assert got['common_feature_utterances']==1
    with (tmp_path/'summary.csv').open() as f: rows=list(csv.DictReader(f))
    assert len(rows)==4 and all(r['pfer']!='' and r['fed']!='' for r in rows)
    with (tmp_path/'phonetic_common_cohort.csv').open() as f: rows=list(csv.DictReader(f))
    assert all(r['utterances']=='1' and r['reference_phones']=='1' for r in rows)
    # A wholly unscorable common cohort cannot be marked complete.
    original=result('X')
    original['rows'][0]['fed']=original['rows'][0]['pfer']=None
    reports['evaluate']['primary_greedy_results']['X']=original
    with pytest.raises(ValueError,match='No shared feature-scorable cohort'):
        m.report(tmp_path,tmp_path,{'U5':U5,'X':U5},[('X','U5')])
