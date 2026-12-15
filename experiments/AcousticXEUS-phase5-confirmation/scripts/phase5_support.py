"""Phase 5 split, metric recovery and independent segment probes."""
from collections import Counter, defaultdict
import hashlib
import time
import numpy as np
import torch


def split_dev(records, seed):
    # Connected components of reliable speaker and recording cluster identities.
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    seen = {}
    for i, r in enumerate(records):
        keys = [('cluster', r['recording_cluster'])]
        if r.get('speaker_reliable') and r.get('speaker_id'):
            keys.append(('speaker', r['speaker_id']))
        for key in keys:
            if key in seen: parent[find(i)] = find(seen[key])
            else: seen[key] = i
    groups = defaultdict(list)
    for i, r in enumerate(records): groups[find(i)].append(r)
    if len(groups) < 2: raise ValueError('Need at least two independent development components')
    keys = sorted(groups, key=lambda k: hashlib.sha256(f'{seed}:{groups[k][0]["utt_id"]}'.encode()).hexdigest())
    n = max(1, min(len(keys)-1, round(len(keys)*.25)))
    return [r for k in keys[:n] for r in groups[k]], [r for k in keys[n:] for r in groups[k]]


def attach_metrics(row, ref, hyp):
    from src.evaluation.metrics import token_metrics
    m = token_metrics(list(ref), list(hyp), features=True)
    row.update(reference_tokens=list(ref), hypothesis_tokens=list(hyp), fed=m['fed'], pfer=m['pfer'], unsupported_ipa=m['unsupported_ipa'])
    if m['errors'] != row['errors']: raise ValueError('Metric scoring mismatch')
    return row


def feature_summary(rows):
    supported = [r for r in rows if r.get('fed') is not None]
    n = sum(r['n'] for r in supported)
    return dict(fed=sum(r['fed'] for r in supported) if supported else None,
                pfer=100*sum(r['fed'] for r in supported)/n if n else None,
                feature_metric_utterances=len(supported), feature_metric_phones=n,
                unsupported_ipa=sorted({t for r in rows for t in r.get('unsupported_ipa', [])}))


def feature_pair(a,b,seed,repetitions=1000):
    bmap={r['id']:r for r in b}; groups=defaultdict(lambda: [0.,0.])
    if len(bmap)!=len(b) or set(bmap)!={r['id'] for r in a}: raise ValueError('Feature comparison membership differs')
    for r in a:
        s=bmap[r['id']]
        if r['n']!=s['n'] or r['cluster']!=s['cluster']: raise ValueError('Feature comparison reference differs')
        if r.get('fed') is not None and s.get('fed') is not None:
            g=groups[r['cluster']]; g[0]+=r['fed']-s['fed']; g[1]+=r['n']
    if not groups: return {'status':'no_common_supported_rows'}
    x=np.asarray(list(groups.values())); rng=np.random.default_rng(seed)
    sums=np.asarray([x[rng.integers(len(x),size=len(x))].sum(0) for _ in range(repetitions)])
    valid=sums[:,1]>0; total=x.sum(0)
    if not total[1]: return {'status':'no_common_reference_phones'}
    return {'status':'scored','common_phones':int(total[1]),'fed_delta':float(total[0]),'pfer_delta_pp':float(100*total[0]/total[1]),'pfer_ci95_pp':np.quantile(100*sums[valid,0]/sums[valid,1],[.025,.975]).tolist()}


def segment_probes(train, dev, paths, lookup, normalize, groups, seed, epochs, device):
    """Oracle reference-boundary classification, never used to decode sequences."""
    from scripts.phase5_recognition import shuffled

    data={}; coverage=Counter()
    for split, records in [('training',train),('evaluation',dev)]:
        rows=[]
        for r in records:
            with np.load(paths[r['utt_id']],allow_pickle=False) as z:
                times=z['times']; ac=z['acoustic']; layers={k[6:]:z[k] for k in z.files if k.startswith('layer_')}
                perm=shuffled(ac,r['utt_id'],seed)
                for v in r.get('intervals',[]):
                    if v.get('kind','known')!='known' or not v.get('phone'): continue
                    coverage[split+'_intervals']+=1
                    ids=lookup[normalize(v['phone'])]; keep=(times>=v['start_sec'])&(times<v['end_sec'])
                    if len(ids)!=1 or not keep.any(): continue
                    a=ac[keep]; chunks=np.array_split(a,3)
                    rows.append(dict(y=ids[0],language=r.get('language','unknown'),cluster=r['recording_cluster'],speaker=r.get('speaker_id') if r.get('speaker_reliable') else None,ac=a.mean(0),shuffle=perm[keep].mean(0),trajectory=np.concatenate([c.mean(0) if len(c) else a.mean(0) for c in chunks]),layers={k:x[keep].mean(0) for k,x in layers.items()}))
                    coverage[split+'_scored']+=1
        data[split]=rows
    tr,ev=data['training'],data['evaluation']
    if not tr or not ev: return {'status':'no_verified_segment_support','coverage':dict(coverage)}
    speakers={r['speaker'] for r in tr if r['speaker']}; clusters={r['cluster'] for r in tr}
    ev=[r for r in ev if r['cluster'] not in clusters and (not r['speaker'] or r['speaker'] not in speakers)]
    if not ev: return {'status':'no_speaker_disjoint_segments','coverage':dict(coverage)}
    classes=sorted({r['y'] for r in tr}); mapping={k:i for i,k in enumerate(classes)}
    known=[r for r in ev if r['y'] in mapping]
    coverage['evaluation_unseen_phone']=len(ev)-len(known)
    if not known or len(classes)<2: return {'status':'insufficient_shared_classes','coverage':dict(coverage)}
    ev=known; y=np.array([mapping[r['y']] for r in tr]); yt=np.array([mapping[r['y']] for r in ev]); width=len(tr[0]['ac']); d=width//4
    def vec(r,arm):
        h=r['layers']['final']; a=r['ac']; zero=np.zeros_like(a)
        if arm.startswith('layer-'): return np.r_[r['layers'][arm[6:]],zero]
        if arm=='multilayer': return np.concatenate([r['layers'][k] for k in sorted(r['layers'])])
        if arm=='trajectory': return np.r_[h,r['trajectory']]
        if arm=='trajectory-control': return np.r_[h,np.zeros_like(r['trajectory'])]
        if arm=='acoustic-only': return np.r_[np.zeros_like(h),a]
        if arm=='shuffled': return np.r_[h,r['shuffle']]
        if arm=='absolute': return np.r_[h,np.r_[a[:d],np.zeros(d),a[2*d:]]]
        if arm=='utterance-normalized': return np.r_[h,np.r_[np.zeros(d),a[d:]]]
        if arm.startswith('group-'):
            mask=np.zeros(width,bool); idx=groups[arm[6:]]
            for j in range(4): mask[np.asarray(idx)+j*d]=True
            return np.r_[h,np.where(mask,a,0)]
        return np.r_[h,a]
    arms=['layer-'+k for k in sorted(tr[0]['layers'])]+['multilayer','acoustic-only','combined','shuffled','absolute','utterance-normalized','trajectory','trajectory-control']+['group-'+k for k in groups]
    result={}
    for arm in arms:
        start=time.monotonic(); x=np.stack([vec(r,arm) for r in tr]); t=np.stack([vec(r,arm) for r in ev]); mu=x.mean(0); sd=np.maximum(x.std(0),1e-5)
        x=torch.tensor(np.clip((x-mu)/sd,-20,20),dtype=torch.float32); t=torch.tensor(np.clip((t-mu)/sd,-20,20),dtype=torch.float32)
        torch.manual_seed(seed); model=torch.nn.Sequential(torch.nn.Linear(x.shape[1],128),torch.nn.GELU(),torch.nn.Linear(128,len(classes))).to(device); opt=torch.optim.AdamW(model.parameters(),lr=.001)
        losses=[]
        for e in range(epochs):
            batch_losses=[]
            for ids in np.array_split(np.random.default_rng(seed+e).permutation(len(x)),max(1,(len(x)+255)//256)):
                opt.zero_grad(); loss=torch.nn.functional.cross_entropy(model(x[ids].to(device)),torch.tensor(y[ids],device=device));
                if not torch.isfinite(loss): raise ValueError('Nonfinite probe loss')
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True); opt.step(); batch_losses.append(float(loss.detach()))
            losses.append(float(np.mean(batch_losses)))
        with torch.inference_mode(): scores=torch.cat([model(b.to(device)).cpu() for b in t.split(256)]).numpy()
        ranks=np.argsort(-scores,axis=1); pred=ranks[:,0]; conf=Counter((classes[i],classes[j]) for i,j in zip(yt,pred) if i!=j)
        langs=sorted({r['language'] for r in ev}); lang_errors={l:float(np.mean((pred!=yt)[[r['language']==l for r in ev]])) for l in langs}
        result[arm]={'error':float(np.mean(pred!=yt)),'balanced_accuracy':float(np.mean([np.mean(pred[yt==c]==c) for c in np.unique(yt)])),'topk':{str(k):float(np.mean(np.any(ranks[:,:k]==yt[:,None],axis=1))) for k in (1,2,3,5,10)},'confusions':[{'reference_id':i,'prediction_id':j,'count':n} for (i,j),n in conf.most_common()],'language_error':lang_errors,'loss':losses,'parameters':sum(p.numel() for p in model.parameters()),'seconds':time.monotonic()-start}
        print('probe',arm,result[arm]['error'],flush=True)
    return {'status':'scored','coverage':dict(coverage),'training_segments':len(tr),'evaluation_segments':len(ev),'classes':classes,'arms':result,'unseen_languages':sorted({r['language'] for r in ev}-{r['language'] for r in tr})}
