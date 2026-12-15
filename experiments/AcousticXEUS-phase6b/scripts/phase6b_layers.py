"""Frozen XEUS layer aggregation and held-out candidate rescoring."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax
from torch import nn

from scripts.phase6a_export import alignment, components, read, sha
from scripts.phase6a_rescore import distance, load, run


class LayerHead(nn.Module):
    def __init__(self, layers, width, vocab, mode, hidden=128):
        super().__init__()
        self.mode = mode
        self.layers = tuple(layers)
        self.weight = nn.Parameter(torch.zeros(len(layers)))
        self.proj = nn.Linear(width, hidden)
        self.out = nn.Linear(hidden, vocab)
        # Same parameter budget in each arm; gate used only in nonlinear fusion.
        self.gate = nn.Linear(width, 1)

    def forward(self, x):
        # x: frames x layers x width; shared frame-wise projection.
        if self.mode == 'learned':
            weights = self.weight.softmax(0)[None, :, None]
        elif self.mode == 'dynamic':
            weights = self.gate(x).softmax(1)
        else:
            weights = torch.ones_like(x[:, :, :1]) / x.shape[1]
        h = (x * weights).sum(1)
        return self.out(torch.nn.functional.gelu(self.proj(h)))


def train_head(model, rows, arrays, targets, blank, epochs, seed, device):
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for i in np.random.default_rng(seed + epoch).permutation(len(rows)):
            r = rows[i]; uid = r['utt_id']; x = arrays(uid, model.layers)
            y = targets[uid]
            opt.zero_grad(set_to_none=True)
            logits = model(torch.from_numpy(x).to(device))
            loss = nn.functional.ctc_loss(logits.log_softmax(-1)[:, None, :],
                torch.tensor(y, dtype=torch.long, device=device), [len(x)], [len(y)], blank=blank)
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite loss: {uid}')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step(); losses.append(float(loss.detach().cpu()))
        history.append(float(np.mean(losses)))
        print(model.mode, model.layers, epoch+1, history[-1], flush=True)
    return history


def candidate_score(logits, seq, blank):
    # Exact CTC marginal, not a greedy path probability.
    score, _ = alignment(log_softmax(logits.astype(np.float64), axis=-1), seq, blank)
    return score / max(len(logits), 1)


def summarize(records, predictions, groups, seed, reps, baseline):
    from src.evaluation.metrics import token_metrics, aggregate
    rows = [token_metrics(r['reference'], predictions[r['utt_id']], features=True) for r in records]
    ref = [distance(r['reference'], baseline[r['utt_id']]) for r in records]
    clusters = {}
    for r, m, b in zip(records, rows, ref):
        g = clusters.setdefault(groups[r['utt_id']], [0, 0])
        g[0] += m['errors']-b; g[1] += len(r['reference'])
    x = np.array(list(clusters.values())); rng = np.random.default_rng(seed)
    draws = np.array([x[rng.integers(len(x), size=len(x))].sum(0) for _ in range(reps)])
    result = aggregate(rows)
    result['delta_vs_greedy_pp'] = float(100*x[:,0].sum()/x[:,1].sum())
    result['ci95_pp'] = np.quantile(100*draws[:,0]/draws[:,1],[.025,.975]).tolist() if len(x)>1 else None
    return result


def main():
    from src.phase3.training import ctc_target
    from src.phase3.decoding import greedy_decode, prefix_beam_decode
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('phase5','phase6a','output'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda'); p.add_argument('--seed',type=int,default=3001)
    p.add_argument('--epochs',type=int,default=5); p.add_argument('--repetitions',type=int,default=2000)
    p.add_argument('--hidden',type=int,default=128)
    a = p.parse_args()
    if min(a.epochs,a.repetitions,a.hidden)<1: p.error('Positive settings required')
    root=a.phase5.resolve(); prior=a.phase6a.resolve(); out=a.output.resolve()
    for parent in (root,prior):
        if out==parent or parent in out.parents or out in parent.parents: p.error('Output overlaps input')
    if out.exists() and any(out.iterdir()): p.error('Use fresh output directory')
    out.mkdir(parents=True,exist_ok=True)
    identity=read(root/'identity.json'); hist=Path(identity['run']); historical=read(hist/'evaluate.json')
    if identity['baseline']!='D7' or historical['partition']!='development' or historical.get('protected_evaluation_explicitly_enabled'): raise ValueError('Expected development-only D7')
    codec=read(hist/'extract.json')['codec']; vocab=tuple(codec['vocabulary']); blank=int(codec['blank_id'])
    records=[r for r in read(hist/'prepare.json')['records'] if r['partition'] in ('training','development') and (r['partition']=='development' or r['cohort']=='full_utterance')]
    byid={r['utt_id']:r for r in records}; groups=components(records)
    if len(byid)!=len(records): raise ValueError('Duplicate records')
    export=read(prior/'export_identity.json'); previous=read(prior/'summary.json')
    if export['phase5_identity_sha256']!=sha(root/'identity.json') or export['phase5_splits_sha256']!=sha(root/'splits.json'): raise ValueError('Phase 5 provenance mismatch')
    for name in ('fit.jsonl','dev.jsonl'):
        if previous['provenance'][name]!=sha(prior/name): raise ValueError('Phase 6A checksum mismatch')
    fit=load(prior/'fit.jsonl','fit'); dev=load(prior/'dev.jsonl','dev')
    head_ids=set(export['acoustic_fit_ids']); fit_ids={r['utt_id'] for r in fit}; dev_ids={r['utt_id'] for r in dev}
    train_ids={r['utt_id'] for r in records if r['partition']=='training'}
    split=read(root/'splits.json'); cal_ids=set(split['calibration'])
    if fit_ids!=set(export['ranker_fit_ids']) or dev_ids!=set(export['evaluation_ids']) or dev_ids!=set(split['evaluation']) or head_ids|fit_ids!=train_ids: raise ValueError('Membership mismatch')
    sets=[head_ids,fit_ids,dev_ids,cal_ids]
    for i,s in enumerate(sets):
        for t in sets[i+1:]:
            if s&t or {groups[k] for k in s}&{groups[k] for k in t}: raise ValueError('Group leakage')
    paths={}; receipts={}
    for i,r in enumerate(records):
        uid=r['utt_id']; path=root/'local_shards'/f'{i:06d}.npz'; receipt=read(path.with_suffix('.json'))
        if receipt['id']!=uid or sha(path)!=receipt['sha256']: raise ValueError(f'Shard mismatch {uid}')
        paths[uid]=path; receipts[uid]=receipt['sha256']
    with np.load(paths[next(iter(sorted(head_ids)))],allow_pickle=False) as z:
        layers=tuple(sorted(k[6:] for k in z.files if k.startswith('layer_')))
        dims={k:z['layer_'+k].shape[1] for k in layers}
    print('Available layers:',dims,flush=True)
    l12=[k for k in layers if k.lower().replace('_','').replace('-','') in ('12','layer12','l12')]
    if 'final' not in layers or len(l12)!=1 or dims[l12[0]]!=dims['final']: raise ValueError(f'Unsupported final/layer12 schema: {dims}')
    layers=tuple(k for k in layers if dims[k]==dims['final'])
    print('Compatible fusion layers:',layers,flush=True)
    def arrays(uid, selected):
        with np.load(paths[uid],allow_pickle=False) as z:
            x=np.stack([z['layer_'+k] for k in selected],axis=1).astype(np.float32)
            if len(x)!=len(z['base']) or not np.isfinite(x).all(): raise ValueError(f'Bad array {uid}')
        return x
    targets={}; training=[]
    for r in records:
        uid=r['utt_id']
        if uid not in head_ids: continue
        with np.load(paths[uid],allow_pickle=False) as z: frames=len(z['base'])
        y,reason=ctc_target(r['reference'],vocab,blank,frames)
        if reason is None and y: targets[uid]=y; training.append(r)
    if not training: raise ValueError('No valid training targets')
    # Preserve the exact fixed candidate pool; do not use evaluation references for features.
    lookup={}
    for i,t in enumerate(vocab):
        if i!=blank: lookup.setdefault(t,[]).append(i)
    for r in fit+dev:
        if r['reference']!=byid[r['utt_id']]['reference']: raise ValueError('Reference mismatch')
        for c in r['candidates']:
            if any(len(lookup.get(t,[]))!=1 for t in c['phones']): raise ValueError('Ambiguous candidate vocabulary')
    evaluation=[byid[r['utt_id']] for r in dev]; baseline={r['utt_id']:r['candidates'][0]['phones'] for r in dev}
    arms=[('final',('final',),'uniform'),('layer12',(l12[0],),'uniform'),('uniform',layers,'uniform'),('learned',layers,'learned'),('dynamic',layers,'dynamic')]
    report={'settings':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'layers':dims,'fusion_layers':layers,'training_admitted':len(training),'head_fit_utterances':len(head_ids),'ranker_fit_utterances':len(fit),'evaluation_utterances':len(dev),'phase6a_baseline':previous['metrics'],'arms':{},'provenance':{'phase5':sha(root/'identity.json'),'phase6a':sha(prior/'export_identity.json'),'shard_count':len(receipts)}}
    for name,selected,mode in arms:
        torch.manual_seed(a.seed)
        model=LayerHead(selected,dims['final'],len(vocab),mode,a.hidden).to(a.device)
        history=train_head(model,training,arrays,targets,blank,a.epochs,a.seed,a.device)
        model.eval(); pred={}; beam_pred={}; augmented=copy.deepcopy(fit+dev)
        with torch.inference_mode():
            for r in augmented:
                uid=r['utt_id']; x=arrays(uid,selected)
                logits=model(torch.from_numpy(x).to(a.device)).cpu().numpy()
                if uid in dev_ids:
                    pred[uid]=list(greedy_decode(logits,vocab,blank).tokens)
                    beam_pred[uid]=list(prefix_beam_decode(logits,vocab,blank,beam_width=16,token_prune=16).tokens)
                for c in r['candidates']:
                    seq=tuple(lookup[t][0] for t in c['phones'])
                    c['scores']['layer_ctc']=candidate_score(logits,seq,blank)
        f=augmented[:len(fit)]; d=augmented[len(fit):]
        res=run(f,d,['ctc','length','duration'],['layer_ctc'],1.,a.seed,a.repetitions)
        if res['metrics']['neural']!=previous['metrics']['neural']: raise ValueError('Phase 6A neural control failed reproduction')
        res['delta_vs_neural_fraction']=res.pop('delta_per')
        res['metrics']['layer_rescoring']=res['metrics'].pop('neural_acoustic')
        res['weights']['layer_rescoring']=res['weights'].pop('neural_acoustic')
        chosen={r['utt_id']:r['neural_acoustic'] for r in res.pop('predictions')}
        entry={'loss':history,'allocated_parameters':sum(p.numel() for p in model.parameters()),'active_parameters':sum(p.numel() for p in model.proj.parameters())+sum(p.numel() for p in model.out.parameters())+(len(selected) if mode=='learned' else sum(p.numel() for p in model.gate.parameters()) if mode=='dynamic' else 0),'greedy':summarize(evaluation,pred,groups,a.seed,a.repetitions,baseline),'beam':summarize(evaluation,beam_pred,groups,a.seed,a.repetitions,baseline),'fixed_pool':res,'rescored':summarize(evaluation,chosen,groups,a.seed,a.repetitions,baseline)}
        if mode=='learned': entry['layer_weights']=dict(zip(selected,model.weight.softmax(0).detach().cpu().tolist()))
        torch.save({'state':model.state_dict(),'layers':selected,'mode':mode,'vocabulary':vocab,'blank':blank},out/f'{name}.pt')
        report['arms'][name]=entry
        (out/f'{name}.json').write_text(json.dumps(entry,indent=2,allow_nan=False))
        print(name,entry['greedy']['micro']['per'],res['metrics']['layer_rescoring']['per'],flush=True)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__': main()
