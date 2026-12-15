"""CPU-only target compression and feature-specific stability calibration.

No neural training, waveform extraction, or writes to historical inputs.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


GROUP_BUDGET = {'pitch': 4, 'formants': 12, 'energy': 4, 'spectral': 6,
                'harmonicity': 2, 'temporal': 4}
CONDITIONS = ('noise15', 'reverb', 'lowpass', 'resample')


def standardize(train, test):
    """Training-only normalization; unknown coordinates are explicitly masked."""
    mask = np.isfinite(train)
    count = mask.sum(0)
    mean = np.where(mask, train, 0).sum(0) / np.maximum(count, 1)
    variance = np.where(mask, (train - mean)**2, 0).sum(0) / np.maximum(count, 1)
    scale = np.where(variance > 1e-12, np.sqrt(variance), 1)
    def apply(x):
        valid = np.isfinite(x) & (count > 0)
        return np.where(valid, (x-mean)/scale, 0).clip(-10, 10), valid
    a, am = apply(train)
    b, bm = apply(test)
    return a, am, b, bm, mean, scale


def basis(x, k):
    """PCA eigensystem of centered standardized coordinates."""
    center = x.mean(0)
    z = x - center
    eigenvalues, vectors = np.linalg.eigh(z.T @ z / max(1, len(z)-1))
    return center, vectors[:, -k:][:, ::-1], eigenvalues[::-1]


def masked_scores(x, mask, center, components, ridge=.01):
    """Estimate latent scores using only observed coordinates, by mask pattern."""
    patterns, ids = np.unique(mask, axis=0, return_inverse=True)
    scores = np.zeros((len(x), components.shape[1]))
    for i, pattern in enumerate(patterns):
        if not pattern.any():
            continue
        use = ids == i
        v = components[pattern]
        inverse = np.linalg.solve(v.T @ v + ridge*np.eye(v.shape[1]), v.T)
        scores[use] = (x[use][:, pattern] - center[pattern]) @ inverse.T
    return scores


def compress(train, train_mask, test, test_mask, columns, budget, method, iterations=3):
    """Fit a block representation; return scores and test reconstruction."""
    a, am = train[:, columns], train_mask[:, columns]
    b, bm = test[:, columns], test_mask[:, columns]
    k = min(budget, a.shape[1])
    if method == 'selection':
        # Greedy least-redundant selection, fitted only on training frames.
        # Penalize low coverage, constant coordinates and redundancy.
        centered = a-a.mean(0)
        norm = np.linalg.norm(centered, axis=0)
        unit = centered / np.maximum(norm, 1e-12)
        corr = np.abs(unit.T @ unit).clip(0, 1)
        quality = am.mean(0) * (norm > 1e-12)
        chosen = []
        while len(chosen) < k:
            redundancy = corr[:, chosen].max(1) if chosen else np.zeros(len(quality))
            scores = quality * (1-redundancy)
            scores[chosen] = -1
            chosen.append(int(np.argmax(scores)))
        recon = np.zeros_like(b)
        recon[:, chosen] = b[:, chosen]
        return a[:, chosen], b[:, chosen], recon, {'selected': [int(columns[i]) for i in chosen]}
    filled = a.copy()
    if method == 'masked':
        # Iterative low-rank completion updates missing training entries only.
        # Test entries never participate in the fitted basis.
        for _ in range(iterations):
            center, components, _ = basis(filled, k)
            s = (filled-center) @ components
            filled = np.where(am, a, s @ components.T + center)
    center, components, eigenvalues = basis(filled, k)
    if method == 'masked':
        za = masked_scores(a, am, center, components)
        zb = masked_scores(b, bm, center, components)
    elif method == 'pca':
        za, zb = (a-center) @ components, (b-center) @ components
    else:
        raise ValueError(method)
    recon = zb @ components.T + center
    return za, zb, recon, {'center': center.tolist(), 'components': components.tolist(),
                            'eigenvalues': eigenvalues.tolist()}


def variants(groups):
    if set(groups) != set(GROUP_BUDGET):
        raise ValueError('Unexpected acoustic feature groups')
    columns = {}; start = 0
    for group, names in groups.items():
        columns[group] = np.arange(start, start+len(names)); start += len(names)
    if start != 60 or any(len(columns[g]) < GROUP_BUDGET[g] for g in groups):
        raise ValueError('Expected historical 60-dimensional feature schema')
    joint = np.arange(start)
    blocks = [(g, c, GROUP_BUDGET[g]) for g,c in columns.items()]
    return {'joint_pca23': ('pca', [('all', joint, 23)]),
            'joint_pca32': ('pca', [('all', joint, 32)]),
            'group_pca32': ('pca', blocks),
            'joint_masked23': ('masked', [('all', joint, 23)]),
            'group_masked32': ('masked', blocks),
            'group_selection32': ('selection', blocks)}


def compression(source, args, output):
    from .concurrent import PROPS, collect, probe_fit, probe_score
    from .workflow import write_csv, write_json
    x, meta, groups = collect(source, source.rows(), args.seed, args.frames_per_phone)
    partition = np.array([m[0] for m in meta]); language = np.array([m[1] for m in meta])
    cluster = np.array([m[2] for m in meta]); train = partition == 'training'; dev = partition == 'development'
    if not train.any() or not dev.any() or set(cluster[train]) & set(cluster[dev]):
        raise ValueError('Invalid or overlapping train/development clusters')
    folds = [('development', train, dev)]
    for lang in sorted(set(language[train])):
        held = train & (language == lang)
        folds.append(('heldout:'+lang, train & ~np.isin(cluster, cluster[held]) & (language != lang), held))
    probe_rows = []; reconstruction_rows = []; fitted = {}
    names = [n for v in groups.values() for n in v]
    for fold, tr, te in folds:
        if tr.sum() < 30 or te.sum() < 10:
            continue
        a, am, b, bm, mean, scale = standardize(x[tr], x[te])
        representations = {'full60': (a,b), 'missingness60': (am.astype(float),bm.astype(float)),
                           'full120_with_mask': (np.column_stack((a,am)),np.column_stack((b,bm)))}
        models = {}
        for name, (method, blocks) in variants(groups).items():
            aa, bb, specs = [], [], []
            reconstruction = np.zeros_like(b)
            for group, cols, budget in blocks:
                za, zb, recon, spec = compress(a,am,b,bm,cols,budget,method,args.iterations)
                aa.append(za); bb.append(zb); reconstruction[:,cols] = recon
                specs.append({'group':group,'columns':cols.tolist(),'budget':budget,**spec})
            za, zb = np.column_stack(aa), np.column_stack(bb)
            # Use training-only scaling on latent coordinates for comparable ridge regularization.
            za, _, zb, _, lc, ls = standardize(za,zb)
            representations[name] = (za,zb)
            representations[name+'_with_mask'] = (np.column_stack((za,am)),np.column_stack((zb,bm)))
            models[name] = {'method':method,'blocks':specs,'latent_center':lc.tolist(),'latent_scale':ls.tolist()}
            error = (reconstruction-b)**2
            for group, cols in [('all',np.arange(len(names))), *[(g,np.array([names.index(n) for n in nn])) for g,nn in groups.items()]]:
                mask = bm[:,cols]; n = int(mask.sum())
                reconstruction_rows.append(dict(fold=fold,representation=name,group=group,dimensions=za.shape[1],observed=n,
                    rmse=float(np.sqrt(error[:,cols][mask].mean())) if n else None,
                    mae=float(np.abs(reconstruction[:,cols]-b[:,cols])[mask].mean()) if n else None))
        if fold == 'development':
            fitted = dict(feature_names=names,center=mean.tolist(),scale=scale.tolist(),models=models)
        for prop in PROPS:
            y = np.array([m[3].get(prop,'') for m in meta]); yt, ye = y[tr], y[te]
            use, test = yt!='', ye!=''
            if use.sum()<30 or test.sum()<10 or len(np.unique(yt[use]))<2: continue
            classes, n = np.unique(yt[use],return_counts=True); truth=ye[test]; known=np.isin(truth,classes)
            supported=truth[known]; majority=classes[np.argmax(n)]
            probe_rows.append(dict(fold=fold,property=prop,representation='majority',dimensions=0,train_frames=int(use.sum()),
                accuracy=float(np.mean(supported==majority)) if len(supported) else None,
                macro_recall=float(np.mean(np.unique(supported)==majority)) if len(supported) else None,
                supported=int(known.sum()),total=len(truth),classes=len(np.unique(supported))))
            for name,(za,zb) in representations.items():
                model=probe_fit(za[use],yt[use]); score=probe_score(model,zb[test],truth)
                probe_rows.append(dict(fold=fold,property=prop,representation=name,dimensions=za.shape[1],train_frames=int(use.sum()),**score))
        print('Compression fold:',fold,flush=True)
    if not fitted or not probe_rows: raise ValueError('No eligible compression folds')
    write_csv(output/'compression_probes.csv',probe_rows)
    write_csv(output/'compression_reconstruction.csv',reconstruction_rows)
    write_json(output/'compression_models.json',fitted)
    # Match folds and property support against the full-value baseline.
    lookup={(r['fold'],r['property'],r['representation']):r for r in probe_rows}
    deltas=[]
    for r in probe_rows:
        if r['representation'] in ('majority','full60','full120_with_mask','missingness60') or r['macro_recall'] is None or r['classes']<2: continue
        base='full120_with_mask' if r['representation'].endswith('_with_mask') else 'full60'
        ref=lookup[r['fold'],r['property'],base]
        if ref['supported']!=r['supported'] or ref['classes']!=r['classes'] or ref['macro_recall'] is None: raise ValueError('Mismatched probe support')
        deltas.append(dict(fold=r['fold'],property=r['property'],representation=r['representation'],dimensions=r['dimensions'],baseline=base,
                           macro_recall=r['macro_recall'],baseline_macro_recall=ref['macro_recall'],delta_pp=100*(r['macro_recall']-ref['macro_recall'])))
    write_csv(output/'compression_paired_deltas.csv',deltas)
    return {'probe_rows':len(probe_rows),'reconstruction_rows':len(reconstruction_rows),'folds':len(set(r['fold'] for r in probe_rows))}


def isotonic(success, total):
    """Weighted PAVA, with only supported bins and explicit support counts."""
    blocks=[]
    for i,(s,n) in enumerate(zip(success,total)):
        if n<=0: continue
        blocks.append([i,i,float(s),float(n)])
        while len(blocks)>1 and blocks[-2][2]/blocks[-2][3] > blocks[-1][2]/blocks[-1][3]:
            a,b=blocks[-2:]; blocks[-2:]=[[a[0],b[1],a[2]+b[2],a[3]+b[3]]]
    if not blocks: raise ValueError('No calibration support')
    # Unsupported bins interpolate between nearest supported fitted values.
    xs=[]; ys=[]
    for lo,hi,s,n in blocks:
        for i in range(lo,hi+1):
            if total[i]>0: xs.append(i); ys.append(s/n)
    return np.interp(np.arange(len(total)),xs,ys)


def read_stability(path):
    rows=[]; seen=set()
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            if r['partition'] not in ('training','development'): raise ValueError('Unexpected partition')
            key=tuple(r[k] for k in ('partition','language','condition','feature','confidence_bin'))
            if key in seen: raise ValueError('Duplicate reliability aggregate')
            seen.add(key)
            n=int(r['baseline_measured']); paired=int(r['paired']); bin_id=int(r['confidence_bin'])
            stable=float(r['stable_fraction'])*n; confidence=float(r['mean_confidence'])
            if not 0<=stable<=paired+1e-6 or not 0<=paired<=n or n<=0 or not 0<=confidence<=1 or not 0<=bin_id<5:
                raise ValueError('Invalid reliability counts')
            if abs(stable-round(stable))>1e-5: raise ValueError('Nonintegral stable counts')
            rows.append(dict(partition=r['partition'],language=r['language'],condition=r['condition'],feature=r['feature'],bin=bin_id,n=n,s=int(round(stable)),confidence=confidence))
    return rows


def calibration(rows, output, minimum_support=100):
    from .workflow import write_csv, write_json
    # Each condition is fitted separately; pooled excludes gain (legitimate
    # amplitude changes) and clean (reproducibility check, not a nuisance).
    train=defaultdict(lambda:np.zeros((5,2)))
    eligible=[r for r in rows if r['condition'] in CONDITIONS]
    if not eligible: raise ValueError('No eligible stability rows')
    for r in eligible:
        if r['partition']!='training': continue
        for condition in (r['condition'],'pooled'):
            for feature in (r['feature'],'ALL'):
                train[condition,feature][r['bin']]+=[r['s'],r['n']]
    maps={}; map_rows=[]
    for (condition,feature),v in sorted(train.items()):
        if v[:,1].sum()<minimum_support: continue
        # Weak bin-level smoothing avoids hard zero/one estimates.
        supported=v[:,1]>0
        prob=isotonic(v[:,0]+.5*supported,v[:,1]+supported)
        constant=(v[:,0].sum()+.5)/(v[:,1].sum()+1)
        maps[condition,feature]=(prob,constant,v[:,1])
        for b,p in enumerate(prob):
            map_rows.append(dict(condition=condition,feature=feature,confidence_bin=b,probability=float(p),feature_constant=float(constant),training_count=int(v[b,1]),training_successes=int(v[b,0]),interpolated=bool(not supported[b])))
    if not maps: raise ValueError('No supported calibration maps')
    evaluations=[]; sums=defaultdict(lambda:np.zeros(4)); clean=[]
    for r in rows:
        if r['partition']!='development': continue
        n,s=r['n'],r['s']
        if r['condition']=='clean': clean.append((n,s))
        if r['condition'] not in CONDITIONS: continue
        for condition in (r['condition'],'pooled'):
            key=condition,r['feature']; global_key=condition,'ALL'
            if global_key not in maps: raise ValueError('Missing global calibration support')
            global_prob,global_constant,_=maps[global_key]
            prob,constant,support=maps.get(key,maps[global_key]); b=r['bin']
            predictions={'raw_bin_mean':r['confidence'],'global_constant':global_constant,'global_isotonic':global_prob[b],
                         'feature_constant':constant,'feature_isotonic':prob[b]}
            for method,p in predictions.items():
                p=float(p); q=float(np.clip(p,1e-6,1-1e-6))
                # Exact grouped Brier for a constant bin prediction. Raw per-frame
                # probabilities were not retained, so raw_bin_mean is a proxy.
                brier=s*(1-p)**2+(n-s)*p*p
                logloss=-s*np.log(q)-(n-s)*np.log1p(-q)
                for feature in (r['feature'],'ALL'):
                    sums[condition,r['condition'],feature,method]+=[n,brier,logloss,n*abs(p-s/n)]
                evaluations.append(dict(map_condition=condition,condition=r['condition'],language=r['language'],feature=r['feature'],confidence_bin=b,method=method,count=n,stable=s,prediction=p,observed=s/n,training_bin_count=int(support[b]),fallback=key not in maps))
    if not evaluations: raise ValueError('No development calibration rows')
    summary=[dict(map_condition=m,condition=c,feature=f,method=k,count=int(v[0]),brier=float(v[1]/v[0]),log_loss=float(v[2]/v[0]),stratum_absolute_calibration_error=float(v[3]/v[0])) for (m,c,f,k),v in sorted(sums.items())]
    write_csv(output/'reliability_maps.csv',map_rows); write_csv(output/'reliability_development.csv',summary)
    write_csv(output/'reliability_development_bins.csv',evaluations)
    write_json(output/'reliability_calibration_notes.json',dict(conditions=list(CONDITIONS),minimum_training_feature_count=minimum_support,
        event='retained and absolute error <= 0.5 historical training standard deviation',raw_baseline='mean confidence per aggregate bin, not per-frame Brier',
        pooled='training maps pooled over listed conditions; evaluated separately per development condition',
        clean_count=sum(x[0] for x in clean),clean_stable=sum(x[1] for x in clean),
        caveat='Stability is not correctness. Counts are correlated feature-frame observations, not independent trials. No confidence intervals or deployed calibration claim.'))
    return {'maps':len(maps),'development_rows':len(summary)}


def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    from .cache_reader import HistoricalCache, digest, read
    from .workflow import write_json
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('reference-run','config','concurrent-run','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--cache-dir',type=Path); parser.add_argument('--seed',type=int,default=3301)
    parser.add_argument('--frames-per-phone',type=int,default=3); parser.add_argument('--iterations',type=int,default=3)
    parser.add_argument('--minimum-support',type=int,default=100)
    parser.add_argument('--task',choices=('all','compression','calibration'),default='all')
    args=parser.parse_args()
    if min(args.frames_per_phone,args.iterations,args.minimum_support)<1: parser.error('Budgets must be positive')
    root=args.reference_run.resolve(); cache=(args.cache_dir or root/'acoustics').resolve(); output=args.output.resolve(); concurrent=args.concurrent_run.resolve()
    if any(output==p or p in output.parents or output in p.parents for p in (root,cache,concurrent)):
        raise ValueError('Output must be separate from historical inputs')
    with (root/'.workflow.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        source=HistoricalCache(root,cache)
        if digest(args.config)!=source.pre['config_sha256']: raise ValueError('Historical config required')
        manifest=read(concurrent/'manifest.json'); status=read(concurrent/'status.json')
        if status['status']!='complete' or manifest.get('protected') is not False or manifest['cache_identity']!=source.fingerprint or manifest['config_sha256']!=digest(args.config) or manifest['source_state_sha256']!=digest(root/'workflow_state.json'):
            raise ValueError('Concurrent results do not match historical inputs')
        if args.task in ('all','calibration') and not status.get('stability'): raise ValueError('Concurrent stability audit required')
        if args.task in ('all','compression') and (manifest['seed']!=args.seed or manifest['frames_per_phone']!=args.frames_per_phone): raise ValueError('Match historical probe sampling settings')
        stability_path=concurrent/'reliability_stability.csv'
        output.mkdir(parents=True,exist_ok=False)
        write_json(output/'manifest.json',dict(reference=str(root),cache_identity=source.fingerprint,config_sha256=digest(args.config),
            source_state_sha256=digest(root/'workflow_state.json'),concurrent_manifest_sha256=digest(concurrent/'manifest.json'),
            stability_sha256=digest(stability_path) if stability_path.is_file() else None,seed=args.seed,frames_per_phone=args.frames_per_phone,
            iterations=args.iterations,minimum_support=args.minimum_support,task=args.task,protected=False,
            implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        result={}
        try:
            for name,fn in [('compression',lambda:compression(source,args,output)),('calibration',lambda:calibration(read_stability(stability_path),output,args.minimum_support))]:
                if args.task not in ('all',name): continue
                write_json(output/'status.json',dict(status='running',stage=name,**result)); result[name]=fn()
            write_json(output/'status.json',dict(status='complete',cache_hits=source.cache.hits,**result))
        except Exception as exc:
            write_json(output/'status.json',dict(status='failed',error=str(exc),**result)); raise


if __name__=='__main__': main()
