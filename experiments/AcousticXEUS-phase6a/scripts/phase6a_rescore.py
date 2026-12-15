"""Frozen candidate rescoring; input contract in docs/phase6a.md."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(row[j]+1, nxt[-1]+1, row[j-1]+(x != y)))
        row = nxt
    return row[-1]


def load(path, split):
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if not rows or len({r['utt_id'] for r in rows}) != len(rows):
        raise ValueError('Empty input or duplicate utterance IDs')
    for r in rows:
        if r['split'] != split or not r['speaker_id'] or not r['dataset']:
            raise ValueError('Unexpected split or missing speaker/dataset')
        if not isinstance(r['reference'], list) or not r['reference']:
            raise ValueError('Expected nonempty reference phone list')
        cs = r['candidates']
        if not cs or len({tuple(c['phones']) for c in cs}) != len(cs):
            raise ValueError('Empty or duplicate candidates')
        for seq in [r['reference']] + [c['phones'] for c in cs]:
            if not isinstance(seq, list) or any(not isinstance(p,str) or not p for p in seq):
                raise ValueError('Expected explicit phone tokens')
    return rows


def matrix(r, keys):
    x = np.array([[c['scores'][k] for k in keys] for c in r['candidates']], dtype=float)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite feature')
    return x


def errors(r):
    return np.array([distance(r['reference'], c['phones']) for c in r['candidates']])


def fit(rows, keys, reg):
    xs = [matrix(r, keys) for r in rows]
    centered = [x-x.mean(axis=0) for x in xs]
    scale = np.sqrt(np.mean(np.concatenate([x*x for x in centered]), axis=0))
    scale[scale < 1e-8] = 1
    xs = [x/scale for x in centered]
    ys = [errors(r) for r in rows]
    targets = [(y == y.min()) / (y == y.min()).sum() for y in ys]
    def objective(w):
        loss = reg * np.dot(w,w)/2
        grad = reg*w.copy()
        for x,t in zip(xs,targets):
            z = x@w
            l = logsumexp(z)
            loss += (l-t@z)/len(xs)
            grad += x.T@(np.exp(z-l)-t)/len(xs)
        return loss, grad
    result = minimize(objective, np.zeros(len(keys)), jac=True, method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(result.message)
    return result.x/scale


def evaluate(rows, choices):
    es = np.array([errors(r)[i] for r,i in zip(rows,choices)])
    ns = np.array([len(r['reference']) for r in rows])
    return {'errors': int(es.sum()), 'reference_phones': int(ns.sum()), 'per': float(es.sum()/ns.sum())}, es, ns


def run(fitting, dev, neural, acoustic, reg, seed, reps):
    for key in ('utt_id',):
        if {r[key] for r in fitting} & {r[key] for r in dev}:
            raise ValueError('Utterance leakage')
    if {(r['dataset'],r['speaker_id']) for r in fitting} & {(r['dataset'],r['speaker_id']) for r in dev}:
        raise ValueError('Speaker leakage')
    if len(set(neural+acoustic)) != len(neural+acoustic) or not neural or not acoustic:
        raise ValueError('Need distinct neural and acoustic feature names')
    choices = {'historical': [0 for r in dev], 'oracle': [int(errors(r).argmin()) for r in dev]}
    weights = {}
    for name, keys in [('neural',neural), ('neural_acoustic',neural+acoustic)]:
        w = fit(fitting,keys,reg)
        weights[name] = dict(zip(keys,w.tolist()))
        choices[name] = [int((matrix(r,keys)@w).argmax()) for r in dev]
    metrics = {k:evaluate(dev,v)[0] for k,v in choices.items()}
    _, a, n = evaluate(dev,choices['neural_acoustic'])
    _, b, _ = evaluate(dev,choices['neural'])
    groups = {}
    for i,r in enumerate(dev):
        groups.setdefault((r['dataset'],r['speaker_id']),[]).append(i)
    d = np.array([sum((a-b)[idx]) for idx in groups.values()]); counts = np.array([sum(n[idx]) for idx in groups.values()])
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(reps):
        idx = rng.integers(len(d),size=len(d))
        boot.append(float(d[idx].sum()/counts[idx].sum()))
    return {'metrics':metrics,'weights':weights,'delta_per':float((a-b).sum()/n.sum()),'speaker_bootstrap_ci95':np.quantile(boot,[.025,.975]).tolist() if len(d)>1 else None,'fit_utterances':len(fitting),'dev_speakers':len(d),'predictions':[{'utt_id':r['utt_id'], **{k:r['candidates'][v[i]]['phones'] for k,v in choices.items()}} for i,r in enumerate(dev)]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('fit','dev','output'): p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--neural',nargs='+',required=True); p.add_argument('--acoustic',nargs='+',required=True)
    p.add_argument('--regularization',type=float,default=1.0); p.add_argument('--seed',type=int,default=3001); p.add_argument('--repetitions',type=int,default=2000)
    a=p.parse_args()
    if not np.isfinite(a.regularization) or a.regularization<=0 or a.repetitions<1: p.error('Invalid regularization or repetitions')
    result=run(load(a.fit,'fit'),load(a.dev,'dev'),a.neural,a.acoustic,a.regularization,a.seed,a.repetitions)
    result['provenance']={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in [('fit',a.fit),('dev',a.dev)]}
    result['settings']={'regularization':a.regularization,'seed':a.seed,'repetitions':a.repetitions}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)

if __name__=='__main__': main()
