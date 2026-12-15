#!/usr/bin/env python3
"""Unattended Phase 3D follow-up: matched clean statistics, then waveform robustness.
Run from Bascom using the existing shared Python environment. No training or
remote writes. New output only. Historical files and checkpoints stay read-only.
"""
from __future__ import annotations
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import defaultdict
from contextlib import ExitStack
from types import SimpleNamespace

BASE_MODELS = {"D0": "D0", "D-pm": "D-pm", "D5-W002": "D5", "Shuffled-W002": "D-shuffled"}
CONDITIONS = ("clean", "pitch=-2", "pitch=2", "formant=0.9", "formant=1.1", "noise=10", "reverberation=0.4", "speaking_rate=0.9", "speaking_rate=1.1", "gain=-6", "lowpass=4000")
IDENTITY_FIELDS = ("utt_id", "partition", "reference", "cohort", "recording_cluster", "language", "audio_sha256", "native_crop", "source_sample_rate", "duration_sec", "intervals")

def require(value, message):
    if not value:
        raise ValueError(message)

def read(path):
    return json.loads(Path(path).read_text())

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def stable(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()

def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)

def write_csv(path, rows):
    require(rows, 'Empty CSV')
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)

def receipt(run, stage):
    path = run / f'{stage}.json'
    state = read(run / 'workflow_state.json').get(stage, {})
    require(state.get('fingerprint') and path.is_file() and state.get('sha256') == digest(path), f'Invalid {stage} receipt: {run}')
    return read(path)

def index(rows):
    out = {r['utt_id']:r for r in rows}
    require(len(out)==len(rows) and out, 'Empty or duplicate utterance IDs')
    return out

def identities(prepared):
    return {r['utt_id']:{k:r.get(k) for k in IDENTITY_FIELDS} for r in prepared['records'] if r['partition']=='development'}

def sources(args):
    base, sweep = args.phase3d / 'pilot-reconstruction-v2', args.phase3d / 'pilot-weight-sweep-v1'
    runs = { 'base':base, **{tag:sweep/tag for tag in ('w010','w050','w100')} }
    result={}; common=None; codec=None
    for tag, run in runs.items():
        pre, prep, ev, cal, ext = [receipt(run,s) for s in ('preflight','prepare','evaluate','calibrate','extract')]
        require(not pre['synthetic'] and not pre['protected_evaluation_enabled'] and ev['partition']=='development' and not ev['protected_evaluation_explicitly_enabled'], f'Non-development source: {run}')
        ident = identities(prep)
        require(ident and all(r['reference'] for r in ident.values()), 'Empty development references')
        if common is None: common=ident
        require(common==ident, f'Development identity mismatch: {tag}')
        current={k:ext['codec'][k] for k in ('identity','vocabulary','blank_id','dimensions','dtype')}
        if codec is None: codec=current
        require(codec==current, f'Neural cache identity mismatch: {tag}')
        names=BASE_MODELS if tag=='base' else {f'D5-W{tag[1:]}':'D5', f'Shuffled-W{tag[1:]}':'D-shuffled'}
        for label,name in names.items():
            greedy=index(ev['primary_greedy_results'][name]['rows'])
            decoder=cal['experiments'][name]['selected']
            calibrated=ev['decoder_calibrated_results'].get(name)
            if calibrated is None:
                require(decoder['decoder']=='greedy' and decoder['blank_bias']==0 and decoder['temperature']==1, f'Missing calibrated rows: {label}')
                calibrated=greedy
            else: calibrated=index(calibrated['rows'])
            for rows in (greedy,calibrated):
                require(set(rows)==set(common), f'Prediction membership mismatch: {label}')
                for uid,row in rows.items():
                    ref=common[uid]
                    require(row['reference_tokens']==ref['reference'] and all(row[k]==ref[k] for k in ('cohort','recording_cluster','language')), f'Prediction context mismatch: {label}/{uid}')
            result[label]={'run':run,'name':name,'greedy':greedy,'calibrated':calibrated,'decoder':decoder,'pre':pre,'codec':current}
    return result,common

def metric_effect(groups, signs, metric, repetitions=2000, seed=3301):
    """One recording-cluster sample for all arms; mutual feature support."""
    import numpy as np
    ids=sorted(groups[0])
    require(all(set(g)==set(ids) for g in groups), 'Comparison membership mismatch')
    if metric in ('pfer','fed'):
        ids=[uid for uid in ids if all(g[uid]['fed'] is not None for g in groups)]
    if not ids: return None
    clusters=sorted({groups[0][uid]['recording_cluster'] for uid in ids})
    lookup={c:i for i,c in enumerate(clusters)}
    denom=np.zeros(len(clusters)); num=np.zeros((len(groups),len(clusters)))
    field={'per':'errors','pfer':'fed','fed':'fed','deletion_rate':'deletions','insertion_rate':'insertions','substitution_rate':'substitutions'}[metric]
    for uid in ids:
        r=groups[0][uid]; j=lookup[r['recording_cluster']]; n=r['reference_phone_count']
        require(all(g[uid]['reference_phone_count']==n and g[uid]['recording_cluster']==r['recording_cluster'] and g[uid]['reference_tokens']==r['reference_tokens'] for g in groups),'Incompatible reference/cluster')
        denom[j]+=n
        for i,g in enumerate(groups): num[i,j]+=g[uid][field]
    require(denom.sum()>0 and (denom>0).all(),'Invalid reference denominator')
    signs=np.asarray(signs); delta=signs@num
    scale=1 if metric=='fed' else 100/denom.sum()
    draws=np.random.default_rng(seed).integers(0,len(clusters),size=(repetitions,len(clusters)))
    vals=delta[draws].sum(axis=1)
    if metric!='fed': vals=100*vals/denom[draws].sum(axis=1)
    lo,hi=np.quantile(vals,[.025,.975])
    return {'difference':float(delta.sum()*scale),'ci95_low':float(lo),'ci95_high':float(hi),'clusters':len(clusters),'matched_examples':len(ids),'matched_reference_phones':int(denom.sum()),'bootstrap_repetitions':repetitions,'nominal_unadjusted':True}

def effect_rows(groups, signs, **labels):
    for metric in ('per','pfer','fed','deletion_rate','insertion_rate','substitution_rate'):
        effect=metric_effect(groups,signs,metric)
        if effect: yield {**labels,'metric':metric,**effect}

def paired(args):
    from src.evaluation.reevaluate import score_record
    src,cohort=sources(args)
    scored={label:{mode:{uid:score_record(r,'phone_aware') for uid,r in m[mode].items()} for mode in ('greedy','calibrated')} for label,m in src.items()}
    pairs=[('D5-W050','Shuffled-W050'),('D5-W050','D0'),('Shuffled-W050','D0'),('D5-W050','D5-W002'),('Shuffled-W050','Shuffled-W002'),('D5-W050','D-pm'),('Shuffled-W050','D-pm'),('D5-W010','Shuffled-W010'),('D5-W100','Shuffled-W100')]
    rows=[]
    for mode in ('greedy','calibrated'):
        for a,b in pairs:
            rows.extend(effect_rows([scored[a][mode],scored[b][mode]],[1,-1],decoder=mode,candidate=a,control=b))
    write_csv(args.output/'paired_summary.csv',rows)
    write(args.output/'paired_readiness.json',{'status':'complete','cohort_fingerprint':stable(cohort),'utterances':len(cohort),'comparisons':len(pairs)*2,'warning':'Nominal exploratory intervals; no adjustment for multiple comparisons, one training seed.'})
    print('Paired analysis complete',flush=True)

def exact_config(args, model):
    expected=model['pre']['config_sha256']; candidates=list((args.ax3d/'configs').rglob('*.toml'))
    if args.original_config: candidates.insert(0,args.original_config)
    config=next((p for p in candidates if p.is_file() and digest(p)==expected),None)
    require(config is not None, f'Cannot locate exact original config for {model["run"]}; pass --original-config if needed')
    return config

def balanced_subset(cohort, maximum):
    # Deterministic recording-cluster round robin, no known-span boundary issues.
    buckets=defaultdict(list)
    for uid,r in cohort.items():
        if r['cohort']=='full_utterance': buckets[r['recording_cluster']].append(uid)
    for c in buckets: buckets[c].sort(key=lambda uid:stable([3301,uid]))
    selected=[]
    while len(selected)<maximum and any(buckets.values()):
        for c in sorted(buckets,key=lambda c:stable([3301,c])):
            if buckets[c] and len(selected)<maximum: selected.append(buckets[c].pop(0))
    require(selected,'No full utterance development examples')
    return selected

def infer(args):
    import numpy as np
    import torch
    from src.phase3d.post_training import PostTrainingWorkflow, _historical_receipts
    from src.phase3.calibration import Calibration, calibrate_logits
    from src.phase3.decoding import greedy_decode, prefix_beam_decode
    from src.robustness.perturbations import perturb
    src,cohort=sources(args)
    labels=list(BASE_MODELS)+['D5-W050','Shuffled-W050']
    src={k:src[k] for k in labels}
    selected=balanced_subset(cohort,args.examples)
    identity={'schema':'phase3d-followup-robustness-v1','models':labels,'cohort_fingerprint':stable({uid:cohort[uid] for uid in selected}),'examples':len(selected),'conditions':list(CONDITIONS),'decoders':['greedy','calibrated'],'full_utterance_only':True,'protected':False,'checkpoint_hashes':{},'source_receipts':{}}
    local=args.output/'local'; local.mkdir(exist_ok=True)
    with ExitStack() as stack, torch.inference_mode():
        workflows={}; models={}
        for label,m in src.items():
            run=m['run']
            if run not in workflows:
                lock=stack.enter_context((run/'.workflow.lock').open('rb')); fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
                identity['source_receipts'][run.name]=_historical_receipts(run)
                config=exact_config(args,m)
                workflows[run]=PostTrainingWorkflow(SimpleNamespace(config=config,mode='pilot',device=args.device,neural_run=None,phase3a_artifact_dir=None),run)
            wf=workflows[run]
            model=wf._load_model(m['name']).deployment_copy().to(args.device).eval()
            require(model.head_strategy=='replacement' and wf._a7(m['name']) is None,'Unsupported residual/head strategy')
            models[label]=model
            identity['checkpoint_hashes'][label]=wf.checkpoint_hashes[m['name']]
        first=next(iter(workflows.values())); recognizer=first._frozen_recognizer()
        require(all(w._codec()['identity']['checkpoint_sha256']==first.checkpoint_sha256 for w in workflows.values()),'Frozen backbone checksum mismatch')
        layers=tuple(dict.fromkeys(k for model in models.values() for k in model.input_dims))
        records=index(first._records());
        def predict(wave):
            obs=recognizer.phase3_ctc_output(wave,representations=layers,heads=('final',))
            require(list(obs.vocabulary)==first._codec()['vocabulary'] and obs.blank_id==first._codec()['blank_id'],'Vocabulary mismatch')
            mask=torch.from_numpy(obs.valid_mask)[None].to(args.device)
            reps={k:torch.from_numpy(v)[None].to(args.device) for k,v in obs.representations.items()}
            times=torch.from_numpy(obs.frame_timestamps_sec)[None].to(args.device)
            out={}
            for label,model in models.items():
                use={k:reps[k] for k in model.input_dims}
                logits=model(use,mask,timestamps=dict.fromkeys(use,times),pretrained_logits=torch.from_numpy(obs.logits['final'])[None].to(args.device))['ipa_logits'][0][mask[0]].cpu().numpy()
                for mode in ('greedy','calibrated'):
                    cfg=src[label]['decoder'] if mode=='calibrated' else {'decoder':'greedy','blank_bias':0.,'temperature':1.}
                    adjusted=calibrate_logits(logits,obs.blank_id,Calibration(blank_bias=cfg['blank_bias'],temperature=cfg['temperature']))
                    if cfg['decoder']=='beam': decoded=prefix_beam_decode(adjusted,obs.vocabulary,obs.blank_id,beam_width=cfg['beam_width'])
                    else: decoded=greedy_decode(adjusted,obs.vocabulary,obs.blank_id)
                    out[label,mode]=list(decoded.tokens)
            return out
        def predict_condition(condition):
            rows=[]; policy=None
            for uid in selected:
                r=records[uid]; clean=first._samples(r); waveform=clean
                if condition!='clean':
                    kind,strength=condition.split('='); variant=perturb(clean,16000,kind,float(strength),seed=int(stable([3301,uid,condition])[:8],16)); waveform=variant.samples
                    policy={'reference_policy':variant.reference_policy,'method':variant.method,'may_cross_phonetic_boundary':variant.may_cross_phonetic_boundary}
                for (label,mode),phones in predict(waveform).items():
                    rows.append({'model':label,'decoder':mode,'condition':condition,'utt_id':uid,'reference_tokens':r['reference'],'hypothesis_tokens':phones,'recording_cluster':r['recording_cluster'],'language':r['language'],'cohort':r['cohort']})
            return rows,policy
        # Complete clean equivalence gate before any perturbation inference.
        clean, _=predict_condition('clean'); mismatch=[]
        for r in clean:
            old=src[r['model']][r['decoder']][r['utt_id']]
            if r['hypothesis_tokens']!=old['hypothesis_tokens']:
                mismatch.append({'model':r['model'],'decoder':r['decoder'],'utt_id':r['utt_id']})
        write(local/'clean_equivalence.json',{'equivalent':not mismatch,'checked':len(clean),'mismatches':mismatch})
        require(not mismatch,f'Clean equivalence failed: {len(mismatch)} token mismatches; paired analysis retained')
        write(local/'clean.json',clean)
        write(local/'identity.json',identity)
        print(f'Clean equivalence passed: {len(clean)} model/decoder/utterance rows',flush=True)
        policies={}
        for i,condition in enumerate(CONDITIONS[1:],1):
            rows,policy=predict_condition(condition); policies[condition]=policy
            write(local/f'condition-{i:02d}.json',rows)
            print(f'Completed condition {condition}',flush=True)
        write(local/'policies.json',policies)
        write(local/'inference_complete.json',{'status':'complete','identity':stable(identity),'conditions':len(CONDITIONS)})

def report(args):
    from src.evaluation.reevaluate import score_record
    from src.evaluation.metrics import aggregate
    local=args.output/'local'; identity=read(local/'identity.json')
    require(read(local/'inference_complete.json')['identity']==stable(identity) and read(local/'clean_equivalence.json')['equivalent'],'Incomplete or invalid robustness inference')
    groups=defaultdict(dict); expected=None
    for i,condition in enumerate(CONDITIONS):
        rows=read(local/('clean.json' if i==0 else f'condition-{i:02d}.json'))
        for row in rows:
            require(row['condition']==condition,'Wrong condition')
            key=(row['model'],row['decoder'],condition)
            require(row['utt_id'] not in groups[key],'Duplicate prediction')
            groups[key][row['utt_id']]=score_record(row,'phone_aware')
        ids={r['utt_id'] for r in rows}
        if expected is None: expected=ids
        require(ids==expected and len(ids)==identity['examples'],'Condition membership mismatch')
    summaries=[]; contrasts=[]
    pairs=[('D5-W050','Shuffled-W050'),('D5-W050','D0'),('Shuffled-W050','D0'),('D5-W050','D5-W002'),('Shuffled-W050','Shuffled-W002'),('D5-W002','Shuffled-W002'),('D-pm','D0')]
    for label in identity['models']:
        for mode in identity['decoders']:
            clean=groups[label,mode,'clean']; require(set(clean)==expected,'Missing clean predictions')
            for condition in CONDITIONS:
                pert=groups[label,mode,condition]; require(set(pert)==expected,'Missing predictions')
                summary=aggregate(list(pert.values())); micro=summary['micro']
                # PFER changes use matched feature support rather than independent denominators.
                summaries.append({'model':label,'decoder':mode,'condition':condition,'utterances':len(pert),'feature_scored':sum(r['fed'] is not None for r in pert.values()),'per':micro['per'],'pfer':micro['pfer'],'fed':micro['fed']})
                if condition!='clean':
                    contrasts.extend(effect_rows([pert,clean],[1,-1],decoder=mode,condition=condition,candidate=label,control=label,contrast='within_model_degradation'))
    for mode in identity['decoders']:
        for condition in CONDITIONS[1:]:
            for a,b in pairs:
                ap,ac,bp,bc=[groups[k] for k in [(a,mode,condition),(a,mode,'clean'),(b,mode,condition),(b,mode,'clean')]]
                contrasts.extend(effect_rows([ap,bp],[1,-1],decoder=mode,condition=condition,candidate=a,control=b,contrast='absolute_perturbed_difference'))
                contrasts.extend(effect_rows([ap,ac,bp,bc],[1,-1,-1,1],decoder=mode,condition=condition,candidate=a,control=b,contrast='difference_in_degradation'))
    write_csv(args.output/'robustness_summary.csv',summaries); write_csv(args.output/'robustness_paired.csv',contrasts)
    write(args.output/'robustness_readiness.json',{'status':'complete','clean_equivalence':'passed','cohort_fingerprint':identity['cohort_fingerprint'],'examples':identity['examples'],'models':identity['models'],'conditions':read(local/'policies.json'),'protected':False,'full_utterance_only':True,'warning':'Exploratory unadjusted intervals; full-utterance subset only. Formant and rate changes are phonetic sensitivity, not guaranteed invariant. No runtime comparison.'})
    print('Robustness analysis complete',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scratch',type=Path,default=Path('/mnt/data1/guest/mari'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda'); p.add_argument('--examples',type=int,default=50)
    p.add_argument('--original-config',type=Path)
    p.add_argument('--stage',choices=('all','paired','infer','report'),default='all')
    args=p.parse_args(); args.scratch=args.scratch.resolve(); args.output=args.output.resolve()
    args.ax3d=args.scratch/'AcousticXEUS-phase3d'; args.axrob=args.scratch/'AcousticXEUS-robustness-evaluation'; args.phase3d=args.scratch/'acousticxeus/phase3d'
    require(args.examples>0,'Positive example count required')
    if args.stage=='all':
        # Fresh output only, never overwrite a historical or partial run.
        args.output.mkdir(parents=True,exist_ok=False)
        with (args.output/'run.lock').open('x') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            base=[sys.executable,str(Path(__file__).resolve()),'--scratch',str(args.scratch),'--output',str(args.output),'--device',args.device,'--examples',str(args.examples)]
            if args.original_config: base+=['--original-config',str(args.original_config.resolve())]
            statuses={}
            for stage,repo in [('paired',args.axrob),('infer',args.ax3d),('report',args.axrob)]:
                if stage=='report' and statuses.get('infer')!='complete': statuses[stage]='skipped'; break
                print(f'=== {stage} ===',flush=True)
                env={**os.environ,'PYTHONPATH':str(repo),'PYTHONUNBUFFERED':'1'}
                result=subprocess.run(base+['--stage',stage],cwd=repo,env=env)
                statuses[stage]='complete' if result.returncode==0 else f'failed ({result.returncode})'
                write(args.output/'status.json',statuses)
            write(args.output/'status.json',statuses)
            if any(v!='complete' for v in statuses.values()): sys.exit(1)
    else:
        require(args.output.is_dir(),'Parent runner must create output directory first')
        {'paired':paired,'infer':infer,'report':report}[args.stage](args)

if __name__=='__main__': main()
