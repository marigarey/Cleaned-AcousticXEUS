"""CPU-only phonetic probes, measurement stability and boundary error audit."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import fcntl
import os
from pathlib import Path
import numpy as np
from scipy import signal

PROPS = ('manner', 'place', 'voicing', 'vowel_height', 'vowel_backness', 'vowel_rounding', 'nasality', 'aspiration')


def probe_fit(x, y, ridge=10.):
    """Fixed regularized least-squares classifier; no external ML dependency."""
    classes, ids = np.unique(y, return_inverse=True)
    if len(classes) < 2:
        return None
    z = np.column_stack((np.ones(len(x)), x))
    penalty = np.eye(z.shape[1])*ridge
    penalty[0, 0] = 0
    weights = 1 / np.bincount(ids)[ids]
    weights *= len(weights)/weights.sum()
    coef = np.linalg.solve(z.T @ (weights[:, None]*z)+penalty,
                           z.T @ (weights[:, None]*np.eye(len(classes))[ids]))
    return classes, coef


def probe_score(model, x, y):
    classes, coef = model
    known = np.isin(y, classes)
    if not known.any(): return dict(accuracy=None, macro_recall=None, supported=0, total=len(y), classes=0)
    pred = classes[np.argmax(np.column_stack((np.ones(known.sum()), x[known])) @ coef, axis=1)]
    truth = y[known]
    return dict(accuracy=float(np.mean(pred==truth)), macro_recall=float(np.mean([np.mean(pred[truth==c]==c) for c in np.unique(truth)])), supported=int(known.sum()), total=len(y), classes=len(np.unique(truth)))


def representation(train, test, mode):
    """Fit centering/scaling exclusively on each fold's training rows."""
    mask = np.isfinite(train); other = np.isfinite(test)
    count = mask.sum(0)
    mean = np.where(mask, train, 0).sum(0)/np.maximum(count,1)
    var = np.where(mask, (train-mean)**2, 0).sum(0)/np.maximum(count,1)
    scale = np.where(var>1e-12, np.sqrt(var), 1)
    a = np.where(mask, (train-mean)/scale, 0).clip(-10,10)
    b = np.where(other & (count>0), (test-mean)/scale, 0).clip(-10,10)
    if mode=='missingness': return mask.astype(float), other.astype(float)
    if mode=='values': return a,b
    return np.column_stack((a,mask)), np.column_stack((b,other))


def collect(source, rows, seed, per_phone):
    from .boundaries import verified_spans
    from src.probes.targets import phonetic_targets
    rng=np.random.default_rng(seed); values=[]; metadata=[]; groups=None
    for row in rows:
        _, aligned, offset=source.tracks(row)
        groups=aligned.groups
        times=aligned.times-offset
        x=np.where(aligned.valid & np.isfinite(aligned.values),aligned.values,np.nan)
        for span in verified_spans(row.get('intervals',[])):
            for phone in span:
                indices=np.flatnonzero(aligned.frame_valid & (times>=phone['start_sec']) & (times<phone['end_sec']))
                if not len(indices): continue
                indices=rng.choice(indices,min(len(indices),per_phone),replace=False)
                props=phonetic_targets(phone['phone'])
                if not props.get('supported'): continue
                for idx in indices:
                    values.append(x[idx]); metadata.append((row['partition'],row['language'],row['recording_cluster'],{p:str(props[p]) for p in PROPS if props.get(p) not in (None,'','unknown')}))
    if not values: raise ValueError('No annotated acoustic frames')
    return np.asarray(values),metadata,groups


def mutual_information(x, y):
    """Empirical MI in bits, observed values only, quantile bins."""
    use=np.isfinite(x); x=x[use]; y=y[use]
    if len(x)<30: return None, len(x)
    edges=np.unique(np.quantile(x,np.linspace(0,1,9)))[1:-1]
    bins=np.searchsorted(edges,x,side='right'); _, labels=np.unique(y,return_inverse=True)
    joint=np.zeros((len(edges)+1,labels.max()+1)); np.add.at(joint,(bins,labels),1)
    joint/=joint.sum(); expected=joint.sum(1)[:,None]*joint.sum(0)[None,:]; mask=joint>0
    return float(np.sum(joint[mask]*np.log2(joint[mask]/expected[mask]))),len(x)


def probes(source, rows, args, output):
    from .workflow import write_csv
    x,meta,groups=collect(source,rows,args.seed,args.frames_per_phone)
    partition=np.array([m[0] for m in meta]); language=np.array([m[1] for m in meta]); cluster=np.array([m[2] for m in meta])
    train=partition=='training'; dev=partition=='development'
    if set(cluster[train]) & set(cluster[dev]): raise ValueError('Recording cluster overlap')
    columns={}; start=0
    for group,names in groups.items(): columns[group]=np.arange(start,start+len(names)); start+=len(names)
    columns['all']=np.arange(x.shape[1]); out=[]
    for group in groups:
        columns['minus_'+group]=np.setdiff1d(columns['all'],columns[group])
    folds=[('development',train,dev)]
    for lang in sorted(set(language[train])):
        held=train & (language==lang); excluded=np.isin(cluster,cluster[held]); folds.append(('heldout:'+lang,train & ~excluded & (language!=lang),held))
    for fold,tr,te in folds:
        for prop in PROPS:
            y=np.array([m[3].get(prop,'') for m in meta]); a=tr & (y!=''); b=te & (y!='')
            if a.sum()<30 or b.sum()<10 or len(np.unique(y[a]))<2: continue
            # Fixed baselines; identical labeled frames for every representation.
            classes,n=np.unique(y[a],return_counts=True); known=np.isin(y[b],classes); truth=y[b][known]
            majority=classes[np.argmax(n)]
            out.append(dict(fold=fold,property=prop,group='all',mode='majority',train_frames=int(a.sum()),accuracy=float(np.mean(truth==majority)) if len(truth) else None,macro_recall=float(np.mean([c==majority for c in np.unique(truth)])) if len(truth) else None,supported=int(known.sum()),total=int(b.sum()),classes=len(np.unique(truth))))
            for group,cols in columns.items():
                for mode in ('values','missingness','values+missingness'):
                    z,w=representation(x[a][:,cols],x[b][:,cols],mode)
                    model=probe_fit(z,y[a]); score=probe_score(model,w,y[b])
                    out.append(dict(fold=fold,property=prop,group=group,mode=mode,train_frames=int(a.sum()),**score))
        print('Probe fold:',fold,flush=True)
    write_csv(output/'phonetic_probes.csv',out)
    mi=[]; names=[n for v in groups.values() for n in v]
    for prop in PROPS:
        y=np.array([m[3].get(prop,'') for m in meta]); use=train & (y!='')
        for j,name in enumerate(names):
            value,n=mutual_information(x[use,j],y[use]); mi.append(dict(property=prop,feature=name,mi_bits=value,observed_frames=n))
    write_csv(output/'training_mutual_information.csv',mi)
    return len(out)


def boundary_errors(source, rows, configs, output):
    from .boundaries import verified_spans, match
    from .workflow import write_csv
    from src.phase3d.boundary import AcousticBoundaryTeacher, BoundaryTeacherConfig
    from src.probes.targets import phonetic_targets
    counts=defaultdict(lambda:np.zeros(2,dtype=int)); details=[]
    teachers={k:AcousticBoundaryTeacher(BoundaryTeacherConfig(**v)) for k,v in configs.items()}
    for row in rows:
        raw,_,offset=source.tracks(row)
        spans=verified_spans(row.get('intervals',[]))
        for name,teacher in teachers.items():
            result=teacher.generate(raw); events=result.times[result.events]-offset
            for span in spans:
                if len(span)<2: continue
                lo,hi=span[0]['start_sec']+.04,span[-1]['end_sec']-.04
                if hi<=lo: continue
                pairs=[(a,b) for a,b in zip(span,span[1:]) if lo<=b['start_sec']<=hi]
                ref=[b['start_sec'] for a,b in pairs]; pred=events[(events>=lo)&(events<=hi)]
                _,_,_,_,matched=match(pred,ref,.02)
                for a,b in pairs:
                    l,r=phonetic_targets(a['phone']),phonetic_targets(b['phone']); edge=b['start_sec']
                    hit=any(abs(edge-m)<1e-8 for m in matched)
                    duration=min(a['end_sec']-a['start_sec'],b['end_sec']-b['start_sec'])
                    bucket='<20' if duration<.02 else '20-40' if duration<.04 else '40-80' if duration<.08 else '>=80'
                    rate=len(span)/(span[-1]['end_sec']-span[0]['start_sec']); speed='<10' if rate<10 else '10-20' if rate<20 else '>=20'
                    scopes={'all':'ALL','language':row['language'],'manner':str(l.get('manner'))+'→'+str(r.get('manner')),'voicing':str(l.get('voicing'))+'→'+str(r.get('voicing')),'adjacent_duration_ms':bucket,'span_phones_per_second':speed}
                    for kind,label in scopes.items(): counts[row['partition'],name,kind,label]+=[1,int(hit)]
                    details.append(dict(partition=row['partition'],teacher=name,utt_id=row['utt_id'],cluster=row['recording_cluster'],language=row['language'],left=a['phone'],right=b['phone'],time_sec=edge,matched=int(hit)))
    write_csv(output/'boundary_error_strata.csv',[dict(partition=p,teacher=t,stratum=s,category=k,reference=int(v[0]),matched=int(v[1]),recall=float(v[1]/v[0])) for (p,t,s,k),v in sorted(counts.items())]); write_csv(output/'boundary_reference_events.csv',details)
    return len(details)


def perturb(x, condition, rng):
    x=np.asarray(x,dtype=np.float64)
    if condition=='gain': return (x*.5).astype(np.float32)
    if condition=='noise15':
        noise=rng.normal(size=len(x)); noise*=np.sqrt(np.mean(x*x)/max(np.mean(noise*noise),1e-20)/10**1.5); return (x+noise).astype(np.float32)
    if condition=='reverb':
        ir=np.zeros(1601); ir[0]=1; ir[400]=.35; ir[960]=.2; ir[1600]=.1; return signal.fftconvolve(x,ir)[:len(x)].astype(np.float32)
    if condition=='resample':
        y=signal.resample_poly(signal.resample_poly(x,3,4),4,3); return y[:len(x)].astype(np.float32)
    if condition=='lowpass': return signal.sosfiltfilt(signal.butter(4,3500,fs=16000,output='sos'),x,padlen=min(15,len(x)-1)).astype(np.float32)
    if condition=='clean': return x.astype(np.float32)
    raise ValueError(condition)


def stability(source, rows, settings, args, output):
    from .workflow import write_csv
    from src.phase3.extraction import _audio
    from src.phase3c.acoustic import Config, extract
    from src.phase3c.alignment import align
    rng=np.random.default_rng(args.seed); cfg=Config(**settings.get('acoustic',{})); scale=np.asarray(source.stats['standard']['scale']); scale=np.maximum(scale,1e-6)
    alignment=settings.get('phase3c',{}).get('alignment','linear'); field=source.geometry['receptive_field_samples']/source.geometry['sample_rate']
    # Stratified sample, capped per language and partition; no tuning against dev.
    strata=defaultdict(list)
    for row in rows: strata[row['partition'],row['language']].append(row)
    chosen=[v[i] for _,v in sorted(strata.items()) for i in rng.choice(len(v),min(args.audio_per_language,len(v)),replace=False)]
    counts=defaultdict(lambda:np.zeros(5)); conditions=('clean','gain','noise15','reverb','resample','lowpass')
    for i,row in enumerate(chosen):
        _,base,offset=source.tracks(row); x=_audio(row)
        for condition in conditions:
            y=perturb(x,condition,rng)
            if len(y)!=len(x): raise ValueError('Perturbation changed audio length')
            raw=extract(y,16000,cfg,offset=offset)
            alt=align(raw,base.times,base.frame_valid,method=alignment,receptive_field_sec=field)
            if alt.names!=base.names or not np.allclose(alt.times,base.times): raise ValueError('Re-extraction geometry mismatch')
            for j,feature in enumerate(base.names):
                valid=base.valid[:,j]&np.isfinite(base.values[:,j])&np.isfinite(base.reliability[:,j]); both=valid&alt.valid[:,j]&np.isfinite(alt.values[:,j]); error=np.abs(alt.values[:,j]-base.values[:,j])/scale[j]
                bins=np.minimum((np.clip(np.nan_to_num(base.reliability[:,j]),0,1)*5).astype(int),4)
                for bucket in range(5):
                    use=valid & (bins==bucket); pair=use&both
                    counts[row['partition'],row['language'],condition,feature,bucket]+=[use.sum(),pair.sum(),np.sum(error[pair]),np.sum(error[pair]<=.5),np.sum(base.reliability[use,j])]
        if (i+1)%10==0: print(f'Stability {i+1}/{len(chosen)}',flush=True)
    write_csv(output/'reliability_stability.csv',[dict(partition=p,language=l,condition=c,feature=f,confidence_bin=b,baseline_measured=int(v[0]),paired=int(v[1]),retention=float(v[1]/v[0]),mean_normalized_error=float(v[2]/v[1]) if v[1] else None,stable_fraction=float(v[3]/v[0]),mean_confidence=float(v[4]/v[0])) for (p,l,c,f,b),v in sorted(counts.items()) if v[0]])
    return len(chosen)


def main():
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    from .cache_reader import HistoricalCache, digest, read
    from .workflow import write_json
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('reference-run','config','selected-configs','output'): parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--cache-dir',type=Path); parser.add_argument('--seed',type=int,default=3301); parser.add_argument('--frames-per-phone',type=int,default=3); parser.add_argument('--audio-per-language',type=int,default=3); parser.add_argument('--task',choices=('all','probes','boundaries','stability'),default='all')
    args=parser.parse_args()
    if min(args.frames_per_phone,args.audio_per_language)<1: parser.error('Sample budgets must be positive')
    from src.phase3d.workflow import Workflow
    root=args.reference_run.resolve(); output=args.output.resolve(); cache=(args.cache_dir or root/'acoustics').resolve()
    if any(output==p or p in output.parents or output in p.parents for p in (root,cache)): raise ValueError('Output must be separate')
    with (root/'.workflow.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB); source=HistoricalCache(root,cache)
        if digest(args.config)!=source.pre['config_sha256']: raise ValueError('Historical configuration required')
        settings=Workflow.load_workflow_config(args.config.resolve()); rows=source.rows(); configs=read(args.selected_configs)['configs']
        from src.phase3d.boundary import BoundaryTeacherConfig
        if configs['baseline']!=asdict(BoundaryTeacherConfig(**settings.get('boundary_teacher',{}))): raise ValueError('Baseline mismatch')
        output.mkdir(parents=True,exist_ok=False); write_json(output/'manifest.json',dict(reference=str(root),cache_identity=source.fingerprint,config_sha256=digest(args.config),selected_sha256=digest(args.selected_configs),source_state_sha256=digest(root/'workflow_state.json'),seed=args.seed,frames_per_phone=args.frames_per_phone,audio_per_language=args.audio_per_language,task=args.task,protected=False))
        result={}
        try:
            for name,fn in [('probes',lambda:probes(source,rows,args,output)),('boundaries',lambda:boundary_errors(source,rows,configs,output)),('stability',lambda:stability(source,rows,settings,args,output))]:
                if args.task not in ('all',name): continue
                write_json(output/'status.json',dict(status='running',stage=name,**result)); result[name]=fn()
            write_json(output/'status.json',dict(status='complete',cache_hits=source.cache.hits,**result))
        except Exception as exc:
            write_json(output/'status.json',dict(status='failed',error=str(exc),**result)); raise

if __name__=='__main__': main()
