"""Read-only Phase 5 recognition diagnostics and direct CTC interventions."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import time
from scripts.phase5_support import split_dev, attach_metrics, feature_summary, feature_pair, segment_probes

import numpy as np
import torch
from scipy.special import log_softmax


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def edits(ref, hyp):
    n, m = len(ref), len(hyp)
    d = np.zeros((n+1, m+1), dtype=np.int32)
    d[:, 0], d[0, :] = np.arange(n+1), np.arange(m+1)
    for i in range(1, n+1):
        for j in range(1, m+1):
            d[i,j] = min(d[i-1,j]+1, d[i,j-1]+1, d[i-1,j-1]+(ref[i-1]!=hyp[j-1]))
    ops = []
    i,j=n,m
    while i or j:
        if i and j and d[i,j] == d[i-1,j-1]+(ref[i-1]!=hyp[j-1]):
            ops.append(('match' if ref[i-1]==hyp[j-1] else 'sub', ref[i-1],hyp[j-1])); i-=1; j-=1
        elif i and d[i,j]==d[i-1,j]+1:
            ops.append(('del',ref[i-1],None)); i-=1
        else:
            ops.append(('ins',None,hyp[j-1])); j-=1
    return int(d[n,m]), ops[::-1]


def nbest(logits, blank, width, prune):
    """CTC prefix beam; retain unique collapsed sequences, not frame paths."""
    beam = {(): (0., -np.inf)}
    for frame in log_softmax(logits.astype(np.float64), axis=-1):
        ids = sorted(set(np.argsort(-frame, kind='stable')[:prune].tolist()+[blank]))
        nxt = {}
        def add(p, b=-np.inf, nb=-np.inf):
            if np.isneginf(b) and np.isneginf(nb): return
            x,y=nxt.get(p,(-np.inf,-np.inf))
            nxt[p]=(np.logaddexp(x,b),np.logaddexp(y,nb))
        for p,(b,nb) in beam.items():
            total=np.logaddexp(b,nb)
            for k in ids:
                if k==blank: add(p,b=total+frame[k])
                elif p and p[-1]==k:
                    add(p,nb=nb+frame[k]); add(p+(k,),nb=b+frame[k])
                else: add(p+(k,),nb=total+frame[k])
        beam=dict(sorted(nxt.items(),key=lambda x:(-np.logaddexp(*x[1]),x[0]))[:width])
    return list(beam)


def summary(rows):
    count=sum(r['n'] for r in rows)
    if not count: raise ValueError('Empty reference denominator')
    result={'phones':count,'utterances':len(rows),'per':100*sum(r['errors'] for r in rows)/count}
    for k in ('sub','del','ins'):
        result[k+'_rate']=100*sum(r[k] for r in rows)/count
    lang=defaultdict(list)
    for r in rows: lang[r['language']].append(r)
    result['language_per']={k:100*sum(r['errors'] for r in v)/sum(r['n'] for r in v) for k,v in lang.items() if sum(r['n'] for r in v)}
    result['macro_per']=float(np.mean(list(result['language_per'].values())))
    result.update(feature_summary(rows))
    return result


def paired(candidate, baseline, seed, repetitions=1000):
    a={r['id']:r for r in candidate}; b={r['id']:r for r in baseline}
    if a.keys()!=b.keys(): raise ValueError('Different evaluation membership')
    groups=defaultdict(lambda: [0,0])
    for key,r in a.items():
        s=b[key]
        if (r['n'],r['cluster'])!=(s['n'],s['cluster']): raise ValueError('Reference mismatch')
        g=groups[r['cluster']]; g[0]+=r['errors']-s['errors']; g[1]+=r['n']
    data=np.asarray(list(groups.values())); rng=np.random.default_rng(seed)
    draws=[]
    for _ in range(repetitions):
        x=data[rng.integers(len(data),size=len(data))].sum(0)
        if x[1]: draws.append(100*x[0]/x[1])
    return {'delta_pp':100*data[:,0].sum()/data[:,1].sum(),'ci95_pp':np.quantile(draws,[.025,.975]).tolist(),'clusters':len(data)}


def row(record, ref, hyp):
    err,ops=edits(ref,hyp); c=Counter(x[0] for x in ops)
    return dict(id=record['utt_id'],language=record.get('language','unknown'),cluster=record['recording_cluster'],n=len(ref),errors=err,sub=c['sub'],ins=c['ins'],**{'del':c['del']})


def feature_matrix(track):
    valid=track.valid & np.isfinite(track.values) & np.isfinite(track.reliability)
    values=np.where(valid,track.values,0).astype(np.float32)
    # Utterance-local scaling, no evaluation labels or population fit.
    count=valid.sum(0); mean=values.sum(0)/np.maximum(count,1)
    centered=np.where(valid,values-mean,0)
    scale=np.sqrt((centered**2).sum(0)/np.maximum(count,1))
    relative=np.where(valid,centered/np.maximum(scale,1e-5),0)
    # Signed log retains absolute cues while controlling units/outliers.
    absolute=np.sign(values)*np.log1p(np.abs(values))
    return np.concatenate([absolute,relative,valid.astype(np.float32),np.where(valid,track.reliability,0)],axis=1).astype(np.float32)


def shuffled(x, key, seed):
    rng=np.random.default_rng(int(hashlib.sha256(f'{seed}:{key}'.encode()).hexdigest()[:16],16))
    return x[rng.permutation(len(x))]


class Head(torch.nn.Module):
    def __init__(self, dim, vocab, hidden):
        super().__init__()
        self.net=torch.nn.Sequential(torch.nn.Linear(dim,hidden),torch.nn.LayerNorm(hidden),torch.nn.GELU(),torch.nn.Linear(hidden,vocab))
        torch.nn.init.zeros_(self.net[-1].weight); torch.nn.init.zeros_(self.net[-1].bias)
    def forward(self,x,base):
        return base+self.net(x)


def main():
    from src.phase3b.cache import RepresentationCache
    from src.phase3d.workflow import Workflow
    from src.phase3.extraction import _audio
    from src.phase3c.acoustic import Config, extract
    from src.phase3c.alignment import align
    from src.phase3.decoding import greedy_decode
    from src.phase3.training import ctc_target
    from src.config import file_sha256
    from src.phase3b.data import collate_sequences, forward_batch
    from src.phase3b.evaluation import _to_device
    from src.phase3d.post_training import PostTrainingWorkflow, _historical_receipts
    import fcntl
    from types import SimpleNamespace
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path); p.add_argument('--config',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path); p.add_argument('--neural-run',type=Path)
    p.add_argument('--phase3a-artifact-dir'); p.add_argument('--mode',default='pilot')
    p.add_argument('--device',default='cuda'); p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=8); p.add_argument('--seed',type=int,default=3001); p.add_argument('--beam',type=int,default=16)
    p.add_argument('--prune',type=int,default=16); p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--split-seed',type=int,default=3001); p.add_argument('--screen-report',type=Path,help='Repeat only passing arms and matched controls'); p.add_argument('--resume',action='store_true'); p.add_argument('--plan-only',action='store_true'); p.add_argument('--baseline',required=True,help='Historical experiment ID, or B0 for pretrained logits')
    a=p.parse_args(); root=a.run.resolve(); out=a.output.resolve()
    if min(a.epochs,a.beam,a.prune,a.hidden,a.batch_size)<1: p.error('Positive settings required')
    if out==root or root in out.parents or out in root.parents or (out.exists() and not a.resume): p.error('Use new output outside historical run')
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    if a.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    lock=(root/'.workflow.lock').open('rb'); fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
    receipts=_historical_receipts(root)
    extraction=read(root/'extract.json'); codec=extraction['codec']; vocab=tuple(codec['vocabulary']); blank=int(codec['blank_id'])
    cache_root=Path(a.neural_run or extraction.get('neural_cache_reused') or root).resolve()/'representations'
    if cache_root in out.parents or out==cache_root or out in cache_root.parents: raise ValueError('Output overlaps cache')
    cache=RepresentationCache(cache_root,identity=codec['identity'],dtype=codec['dtype'],read_only=True)
    config=Workflow.load_workflow_config(a.config.resolve())
    pre=read(root/'preflight.json')
    if pre['synthetic'] or file_sha256(a.config)!=pre['config_sha256']: raise ValueError('Real run and exact historical config required')
    geom=read(root/'estimate.json'); field=geom['receptive_field_samples']/geom['sample_rate']
    records=[r for r in read(root/'prepare.json')['records'] if r['partition'] in ('training','development') and (r['partition']=='development' or r['cohort']=='full_utterance')]
    train=[r for r in records if r['partition']=='training']; dev=[r for r in records if r['partition']=='development']
    if not train or not dev or len({r['utt_id'] for r in records})!=len(records): raise ValueError('Missing or duplicate records')
    if {r['recording_cluster'] for r in train}&{r['recording_cluster'] for r in dev}: raise ValueError('Recording cluster leakage')
    train_speakers={r['speaker_id'] for r in train if r.get('speaker_reliable') and r.get('speaker_id')}
    dev_speakers={r['speaker_id'] for r in dev if r.get('speaker_reliable') and r.get('speaker_id')}
    if train_speakers & dev_speakers: raise ValueError('Reliable speaker leakage in historical partitions; do not silently change reproduction cohort')
    model=None; workflow=None; residual=None
    historical=read(root/'evaluate.json')
    if historical['partition']!='development' or historical.get('protected_evaluation_explicitly_enabled'): raise ValueError('Development-only historical run required')
    if a.baseline=='auto':
        candidates={k:v for k,v in historical['primary_greedy_results'].items() if k!='B0' and (root/k/'checkpoints/best.pt').is_file()}
        if not candidates: raise ValueError('No local trained historical candidates')
        a.baseline=min(candidates,key=lambda k: historical.get('decoder_calibrated_results',{}).get(k,candidates[k])['summary']['micro']['per'])
    if a.baseline!='B0':
        workflow=PostTrainingWorkflow(SimpleNamespace(config=str(a.config.resolve()),mode=a.mode,device=a.device,phase3a_artifact_dir=a.phase3a_artifact_dir,neural_run=a.neural_run),root)
        model=workflow._load_model(a.baseline).to(a.device).eval()
        from src.phase3b.workflow import Workflow as BaseWorkflow
        residual=BaseWorkflow._dataset(workflow,'development',experiment=a.baseline).residual
    plan={'run':str(root),'baseline':a.baseline,'cache':str(cache_root),'training':len(train),'development':len(dev),'checkpoint_sha256':workflow.checkpoint_hashes if workflow else {},'config_sha256':file_sha256(a.config),'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'script_sha256':file_sha256(Path(__file__))}
    if a.screen_report:
        prior=read(a.screen_report)
        if prior.get('split_seed')!=a.split_seed or prior.get('seed')==a.seed: raise ValueError('Confirmation needs same split and different training seed')
    if a.plan_only:
        print(json.dumps(plan,indent=2)); lock.close(); return
    out.mkdir(parents=True,exist_ok=a.resume); shards=out/'local_shards'; shards.mkdir(exist_ok=True)
    output_lock=(out/'.lock').open('a'); fcntl.flock(output_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity={**plan,'receipts':receipts,'screen_report_sha256':file_sha256(a.screen_report) if a.screen_report else None,'settings':{k:str(v) for k,v in vars(a).items() if k not in ('resume','plan_only')},'support_sha256':file_sha256(Path(__file__).with_name('phase5_support.py'))}
    if (out/'identity.json').exists():
        if not a.resume or read(out/'identity.json')!=identity: raise ValueError('Resume identity changed')
    else: write(out/'identity.json',identity)
    if (out/'complete.json').exists(): print('Already complete'); return
    cal_dev, eval_dev=split_dev(dev,a.split_seed)
    write(out/'splits.json',{'calibration':[r['utt_id'] for r in cal_dev],'evaluation':[r['utt_id'] for r in eval_dev]})
    eval_ids={r['utt_id'] for r in eval_dev}
    group_indices=None
    from src.phase3c.acoustic import feature_groups
    group_indices={}; offset_idx=0
    for g,names in feature_groups(Config(**config.get('acoustic',{}))).items():
        group_indices[g]=list(range(offset_idx,offset_idx+len(names))); offset_idx+=len(names)
    extraction_seconds=0.
    targets={}; paths={}; layer_dims=None; acoustic_dim=None
    for i,r in enumerate(records):
        path=shards/f'{i:06d}.npz'; receipt=path.with_suffix('.json')
        if a.resume and path.exists() and receipt.exists():
            saved=read(receipt)
            if saved['id']!=r['utt_id'] or saved['sha256']!=file_sha256(path): raise ValueError('Derived shard integrity failure')
            with np.load(path,allow_pickle=False) as z:
                dims={k[6:]:z[k].shape[1] for k in z.files if k.startswith('layer_')}; ad=z['acoustic'].shape[1]; count=len(z['times'])
            if layer_dims is None: layer_dims=dims; acoustic_dim=ad
            if dims!=layer_dims or ad!=acoustic_dim: raise ValueError('Resumed feature schema differs')
            paths[r['utt_id']]=path; targets[r['utt_id']]=ctc_target(r['reference'],vocab,blank,count); extraction_seconds+=saved['seconds']; continue
        started=time.monotonic()
        item=cache.read(r['utt_id']); mask=item['valid_mask']; times=item['timestamps'][mask]
        base=item['targets']['original_final_logits'][mask].astype(np.float32)
        if model is not None:
            # Reuse exact historical residual teacher if the selected spec requires one.
            from src.phase3b.data import CachedSequenceDataset
            single=CachedSequenceDataset([r],cache,vocab,blank,residual=residual)[0]
            if mask.any():
                with torch.inference_mode():
                    batch=_to_device(collate_sequences([single],inference=True),a.device)
                    base=forward_batch(model,batch)['ipa_logits'][0][batch['mask'][0]].cpu().numpy().astype(np.float32)
        layers={k:np.asarray(v[mask],np.float32) for k,v in item['representations'].items()}
        if not layers or base.shape!=(len(times),len(vocab)) or not np.isfinite(base).all() or any(not np.isfinite(x).all() for x in layers.values()): raise ValueError(f'Bad cache geometry {r["utt_id"]}')
        offset=r.get('native_crop',(0,0))[0]/r['source_sample_rate']
        raw=extract(_audio(r),16000,Config(**config.get('acoustic',{})),offset=offset)
        track=align(raw,times+offset,np.ones(len(times),bool),method='nearest',receptive_field_sec=field)
        acoustic=feature_matrix(track)
        dims={k:v.shape[1] for k,v in layers.items()}
        if layer_dims is None: layer_dims=dims; acoustic_dim=acoustic.shape[1]
        if dims!=layer_dims or acoustic.shape[1]!=acoustic_dim: raise ValueError('Feature schema changed')
        if shutil.disk_usage(shards).free < 2*1024**3+sum(v.nbytes for v in layers.values())+base.nbytes+acoustic.nbytes: raise RuntimeError('Insufficient disk space for derived shards')
        temp=path.with_suffix('.tmp.npz'); np.savez(temp,base=base,acoustic=acoustic,times=times,**{'layer_'+k:v for k,v in layers.items()}); temp.replace(path); paths[r['utt_id']]=path
        elapsed=time.monotonic()-started; extraction_seconds+=elapsed; write(receipt,{'id':r['utt_id'],'sha256':file_sha256(path),'seconds':elapsed})
        targets[r['utt_id']]=ctc_target(r['reference'],vocab,blank,len(times))
        if i%100==0: print(f'extracted {i+1}/{len(records)}',flush=True)
    # Use the repository token-preserving scoring protocol for every arm.
    from src.phase3b.evaluation import token_metrics
    from src.phase3.calibration import Calibration, calibrate_logits
    from src.phase3.decoding import prefix_beam_decode
    selected=read(root/'calibrate.json')['experiments'].get(a.baseline,{}).get('selected',{})
    def calibrated(logits):
        values=calibrate_logits(logits,blank,Calibration(blank_bias=selected.get('blank_bias',0.),temperature=selected.get('temperature',1.)))
        if selected.get('decoder')=='beam': return prefix_beam_decode(values,vocab,blank,beam_width=selected['beam_width']).tokens
        return greedy_decode(values,vocab,blank).tokens
    def score(r,hyp,features=True):
        m=token_metrics(r['reference'],list(hyp),features=False)
        result=row(r,m['reference_tokens'],m['hypothesis_tokens'])
        if result['errors']!=m['errors']: raise ValueError('Scorer mismatch')
        result.update(sub=m['substitutions'],ins=m['insertions'],**{'del':m['deletions']})
        return attach_metrics(result,m['reference_tokens'],m['hypothesis_tokens']) if features else result
    baseline=[]; cal_base=[]; oracle=[]; conf=Counter(); oracle_top=[]
    from src.evaluation.ipa import phone_aware_normalize
    lookup=defaultdict(list)
    for i,t in enumerate(vocab):
        if i!=blank and not t.startswith('<'): lookup[phone_aware_normalize(t)].append(i)
    topk=Counter(); duration=defaultdict(Counter)
    for r in dev:
        with np.load(paths[r['utt_id']]) as z: base=z['base']; times=z['times']
        # Reference-timed segment ranks are diagnostic only; never enter decoding.
        for interval in r.get('intervals',[]):
            if interval.get('kind','known')!='known' or not interval.get('phone'): continue
            ids=lookup[phone_aware_normalize(interval['phone'])]
            keep=(times>=interval['start_sec']) & (times<interval['end_sec'])
            group=duration['short_under_40ms' if interval['end_sec']-interval['start_sec']<.04 else '40ms_or_longer']
            group['intervals']+=1; topk['intervals']+=1
            if len(ids)!=1 or not keep.any(): continue
            scores=log_softmax(base[keep],axis=-1).mean(0); scores[blank]=-np.inf
            rank=int(np.flatnonzero(np.argsort(-scores,kind='stable')==ids[0])[0])+1
            for counter in (topk,group):
                counter['scored']+=1
                for k in (1,2,3,5,10): counter[f'top{k}']+=int(rank<=k)
        greedy=greedy_decode(base,vocab,blank).tokens
        b=score(r,greedy); baseline.append(b); cal_base.append(score(r,calibrated(base)))
        candidates=[score(r,tuple(vocab[k] for k in seq),False) for seq in nbest(base,blank,a.beam,a.prune)]
        oracle_top.append(candidates[0]); oracle.append(min([b,*candidates],key=lambda x:x['errors']))
        m=token_metrics(r['reference'],list(greedy),features=False)
        for op,x,y in edits(m['reference_tokens'],m['hypothesis_tokens'])[1]:
            if op!='match': conf[(op,x,y)]+=1
    for actual, recorded in [(baseline,historical['primary_greedy_results'][a.baseline]),(cal_base,historical.get('decoder_calibrated_results',{}).get(a.baseline,historical['primary_greedy_results'][a.baseline]))]:
        old={r['utt_id']:(r['reference_phone_count'],r['errors']) for r in recorded['rows']}
        new={r['id']:(r['n'],r['errors']) for r in actual}
        if old!=new: raise ValueError('Historical evaluation did not reproduce; refuse intervention training')
    write(out/'recoverability.json',{'greedy':summary(baseline),'historical_calibrated':summary(cal_base),'beam_top1':summary(oracle_top),'greedy_plus_beam_oracle':summary(oracle),'oracle_delta':paired(oracle,baseline,a.seed),'segment_rank_counts':dict(topk),'segment_rank_by_duration':{k:dict(v) for k,v in duration.items()},'confusions':[dict(op=k[0],reference=k[1],hypothesis=k[2],count=v) for k,v in conf.most_common()]})
    write(out/'baseline-consolidation.json',{'scope':'local checkpoint candidates in supplied historical run; not cross-branch consolidation','selected':a.baseline,'historical_candidates':{k:{'greedy_per':v['summary']['micro']['per'],'calibrated_per':historical.get('decoder_calibrated_results',{}).get(k,v)['summary']['micro']['per']} for k,v in historical['primary_greedy_results'].items()}})
    write(out/'target-audit.json',{'training_rejections':dict(Counter(str(targets[r['utt_id']][1]) for r in train)),'reference_phone_frequency':dict(Counter(t for r in records for t in r['reference'])),'unsupported_or_ambiguous':dict(Counter(t for r in records for t in r['reference'] if len(lookup[phone_aware_normalize(t)])!=1)),'annotated_intervals':sum(len(r.get('intervals',[])) for r in records)})
    if not (out/'probes.json').exists() and not a.screen_report: write(out/'probes.json',segment_probes(train,eval_dev,paths,lookup,phone_aware_normalize,group_indices,a.seed,a.epochs,a.device))
    write(out/'historical-full-rows.json',baseline); write(out/'historical-full-calibrated-rows.json',cal_base)
    baseline=[r for r in baseline if r['id'] in eval_ids]; cal_base=[r for r in cal_base if r['id'] in eval_ids]
    def tune(provider):
        # Equal small greedy/beam calibration grid on cluster-disjoint calibration rows.
        grid=[(bias,width) for bias in (-.5,0.,.5) for width in (0,a.beam)]
        totals={g:0 for g in grid}
        for r in cal_dev:
            logits=provider(r)
            for bias,width in grid:
                values=calibrate_logits(logits,blank,Calibration(blank_bias=bias,temperature=1.))
                hyp=prefix_beam_decode(values,vocab,blank,beam_width=width,token_prune=a.prune).tokens if width else greedy_decode(values,vocab,blank).tokens
                totals[bias,width]+=edits(r['reference'],hyp)[0]
        bias,width=min(grid,key=lambda g:totals[g]); rows=[]
        for r in eval_dev:
            values=calibrate_logits(provider(r),blank,Calibration(blank_bias=bias,temperature=1.))
            hyp=prefix_beam_decode(values,vocab,blank,beam_width=width,token_prune=a.prune).tokens if width else greedy_decode(values,vocab,blank).tokens
            rows.append(score(r,hyp))
        return rows,{'blank_bias':bias,'beam_width':width,'grid':[{'bias':b,'width':w,'errors':totals[b,w]} for b,w in grid]}
    def historical_provider(r):
        with np.load(paths[r['utt_id']]) as z: return z['base']
    tuned_base,tuned_settings=tune(historical_provider)
    write(out/'baseline-tuned-rows.json',tuned_base)
    # Direct CTC optimization, not acoustic reconstruction. Same examples/order,
    # same hidden width and exact parameter count for each final-layer control.
    if 'final' not in layer_dims: raise ValueError('Final layer missing')
    layer='final'
    arms=[(f'layer-{k}',k,'zero') for k in layer_dims]+[('acoustic-residual',layer,'acoustic-only'),('combined',layer,'real'),('shuffled',layer,'shuffle')]
    if a.screen_report:
        screen=read(a.screen_report)['arms']; keep={k for k,v in screen.items() if k!='acoustic_adds_value' and v.get('passes_screen')}
        if not keep: raise ValueError('No passing interventions to confirm')
        keep.update(('layer-final','combined','shuffled','acoustic-residual'))
        arms=[arm for arm in arms if arm[0] in keep]
    admitted=[r for r in train if targets[r['utt_id']][1] is None and targets[r['utt_id']][0]]
    if not admitted: raise ValueError('No eligible training targets')
    results={'historical_greedy':summary(baseline),'training_admitted':len(admitted),'training_excluded':len(train)-len(admitted),'arms':{},'historical_tuned':summary(tuned_base),'historical_tuned_settings':tuned_settings,'extraction_seconds':extraction_seconds}
    def inputs(r,k,mode):
        with np.load(paths[r['utt_id']]) as z:
            x=z['layer_'+k]; ac=z['acoustic']; base=z['base']
        if mode=='zero': ac=np.zeros_like(ac)
        elif mode=='shuffle': ac=shuffled(ac,r['utt_id'],a.seed)
        elif mode=='acoustic-only': x=np.zeros_like(x)
        return torch.from_numpy(np.concatenate([x,ac],axis=1)).to(a.device),torch.from_numpy(base).to(a.device)
    for name,k,mode in arms:
        done=out/f'{name}-report.json'
        if a.resume and done.exists():
            results['arms'][name]=read(done); continue
        started=time.monotonic()
        if a.device.startswith('cuda'): torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(a.seed)
        head=Head(layer_dims[k]+acoustic_dim,len(vocab),a.hidden).to(a.device)
        opt=torch.optim.AdamW(head.parameters(),lr=0.001)
        history=[]; validation_history=[]; first_epoch=0; state_path=out/f'{name}-state.pt'
        if a.resume and state_path.exists():
            state=torch.load(state_path,map_location=a.device,weights_only=False); head.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); history=state['history']; validation_history=state['validation_history']; first_epoch=len(history)
        for epoch in range(first_epoch,a.epochs):
            head.train(); order=np.random.default_rng(a.seed+epoch).permutation(len(admitted)); losses=[]
            for start in range(0,len(order),a.batch_size):
                batch_records=[admitted[idx] for idx in order[start:start+a.batch_size]]
                pairs=[inputs(r,k,mode) for r in batch_records]
                ids=[targets[r['utt_id']][0] for r in batch_records]
                lengths=[len(x) for x,_ in pairs]
                x=torch.nn.utils.rnn.pad_sequence([x for x,_ in pairs],batch_first=True)
                base=torch.nn.utils.rnn.pad_sequence([b for _,b in pairs],batch_first=True)
                opt.zero_grad(set_to_none=True); logits=head(x,base)
                loss=torch.nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0,1),torch.tensor([t for seq in ids for t in seq],device=a.device,dtype=torch.long),lengths,[len(seq) for seq in ids],blank=blank)
                if not torch.isfinite(loss): raise ValueError('Nonfinite CTC batch')
                loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(),5.0,error_if_nonfinite=True); opt.step(); losses.append(float(loss.detach().cpu()))
            history.append(float(np.mean(losses))); print(name,epoch+1,history[-1],flush=True)
            head.eval(); validation_rows=[]
            with torch.inference_mode():
                for r in cal_dev:
                    x,b=inputs(r,k,mode); logits=head(x,b).cpu().numpy(); validation_rows.append(score(r,greedy_decode(logits,vocab,blank).tokens,False))
            validation_history.append(summary(validation_rows)['per'])
            tmp=state_path.with_suffix('.tmp'); torch.save({'model':head.state_dict(),'optimizer':opt.state_dict(),'history':history,'validation_history':validation_history},tmp); tmp.replace(state_path)
        head.eval(); rows=[]; cal_rows=[]
        with torch.inference_mode():
            for r in eval_dev:
                x,base=inputs(r,k,mode); logits=head(x,base).cpu().numpy(); rows.append(score(r,greedy_decode(logits,vocab,blank).tokens)); cal_rows.append(score(r,calibrated(logits)))
        def provider(r):
            with torch.inference_mode():
                x,b=inputs(r,k,mode); return head(x,b).cpu().numpy()
        latency_start=time.monotonic()
        for r in eval_dev: provider(r)
        if a.device.startswith('cuda'): torch.cuda.synchronize()
        correction_seconds=(time.monotonic()-latency_start)/len(eval_dev)
        tuned,tuned_config=tune(provider)
        results['arms'][name]={'tuned_summary':summary(tuned),'tuned_settings':tuned_config,'tuned_vs_historical':paired(tuned,tuned_base,a.seed),'tuned_feature_comparison':feature_pair(tuned,tuned_base,a.seed),'seconds':time.monotonic()-started,'cached_input_correction_seconds_per_utterance':correction_seconds,'peak_cuda_bytes':torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None,'summary':summary(rows),'vs_historical':paired(rows,baseline,a.seed),'calibrated_summary':summary(cal_rows),'calibrated_vs_historical':paired(cal_rows,cal_base,a.seed),'loss':history,'validation_greedy_per':validation_history,'parameters':sum(p.numel() for p in head.parameters())}
        write(out/f'{name}-tuned-rows.json',tuned); write(out/f'{name}-rows.json',rows); write(out/f'{name}-calibrated-rows.json',cal_rows); torch.save(head.state_dict(),out/f'{name}.pt'); write(out/'interventions.json',results); write(done,results['arms'][name])
    control=read(out/f'layer-{layer}-rows.json')
    for name in ('combined','shuffled','acoustic-residual'):
        results['arms'][name]['vs_layer_control']=paired(read(out/f'{name}-rows.json'),control,a.seed)
        results['arms'][name]['calibrated_vs_layer_control']=paired(read(out/f'{name}-calibrated-rows.json'),read(out/f'layer-{layer}-calibrated-rows.json'),a.seed)
    decisions={}
    for name,arm in results['arms'].items():
        effect=arm['tuned_vs_historical']; delta=effect['delta_pp']
        language_deltas={l:v-tuned_base_per for l,v in arm['tuned_summary']['language_per'].items() if (tuned_base_per:=summary(tuned_base)['language_per'].get(l)) is not None}
        decisions[name]={'language_delta_pp':language_deltas,'delta_pp':delta,'relative_reduction_percent':-100*delta/summary(tuned_base)['per'] if summary(tuned_base)['per'] else None,'passes_screen':delta<=-1 and effect['ci95_pp'][1]<0,'language_regression_over_2pp':sorted(l for l,v in language_deltas.items() if v>2)}
    acoustic=results['arms']['combined']; control_effect=paired(read(out/'combined-tuned-rows.json'),read(out/'layer-final-tuned-rows.json'),a.seed)
    decisions['acoustic_adds_value']={'delta_pp':control_effect['delta_pp'],'ci95_pp':control_effect['ci95_pp'],'passes_screen':control_effect['delta_pp']<0 and control_effect['ci95_pp'][1]<0 and decisions['combined']['passes_screen'] and acoustic['tuned_summary']['per']<results['arms']['shuffled']['tuned_summary']['per']}
    if not a.screen_report and read(out/'probes.json')['status']!='scored': print('WARNING: independent segment probes lack usable support',flush=True)
    write(out/'decision.json',{'single_seed_development_screen_only':True,'seed':a.seed,'split_seed':a.split_seed,'confirmation_of':str(a.screen_report) if a.screen_report else None,'criteria':'at least 1 pp tuned historical reduction and upper paired cluster bootstrap bound below zero; acoustic must also beat neural-only and shuffled controls','arms':decisions})
    write(out/'interventions.json',results); write(out/'baseline-rows.json',baseline); write(out/'baseline-calibrated-rows.json',cal_base); write(out/'complete.json',{'status':'complete','arms':list(results['arms'])})
    lock.close()


if __name__=='__main__': main()
