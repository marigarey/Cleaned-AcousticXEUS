#!/usr/bin/env python3
"""Read-only analysis of sampled shared gradients; no GPU or model load."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

AUX = ('acoustic', 'acoustic_boundary', 'articulatory', 'boundary')


def stats(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return dict(count=len(values), mean=statistics.fmean(values) if values else None,
                median=statistics.median(values) if values else None,
                minimum=min(values) if values else None, maximum=max(values) if values else None)


def analyze(samples, ratio):
    report = {'sampled_microbatches': len(samples), 'tasks': {}, 'pairs': {}}
    for name in AUX:
        entries = [s['tasks'][name] for s in samples if name in s['tasks']]
        active = [e for e in entries if e['status'] == 'ok']
        weights = [e['weight'] for e in active]
        observed = [e for e in active if 'base_weight' in e and e['base_weight'] > 0]
        report['tasks'][name] = dict(supported=len(active), weight=stats(weights),
            raw_norm=stats(e['raw_norm'] for e in active),
            weighted_to_ctc=stats(e.get('weighted_to_ctc_ratio') for e in active),
            observed_adaptive=len(observed), attenuated=sum(e['weight'] < e['base_weight'] - 1e-12 for e in observed),
            relative_weight=stats(e['weight']/e['base_weight'] for e in observed))
    for key in sorted({key for s in samples for key in s['cosines']}):
        values = [s['cosines'].get(key) for s in samples]
        values = [v for v in values if v is not None and math.isfinite(v)]
        report['pairs'][key] = {**stats(values), 'negative_fraction': sum(v < 0 for v in values)/len(values) if values else None}
    ratios, counterfactual = [], []
    for s in samples:
        ctc = s['tasks']['ctc']
        if ctc['status'] != 'ok' or not ctc['raw_norm']:
            continue
        tasks = [e for name,e in s['tasks'].items() if name != 'ctc' and e['status']=='ok']
        ratios.append(sum(e['weight']*e['raw_norm'] for e in tasks)/ctc['raw_norm'])
        counterfactual.append(sum(e.get('base_weight',e['weight'])*e['raw_norm'] for e in tasks)/ctc['raw_norm'])
    report.update(effective_budget_ratio=stats(ratios), base_budget_ratio=stats(counterfactual),
                  above_budget=sum(v > ratio+1e-8 for v in counterfactual), budget=ratio,
                  note='Base ratios use gradients at the observed model state; not a simulated alternative training trajectory.')
    report['counterfactual_budgets']={str(r):{
        'above_budget':sum(v>r+1e-8 for v in counterfactual),
        'observations':len(counterfactual),
        'mean_scale':statistics.fmean(min(1.,r/v) if v else 1. for v in counterfactual) if counterfactual else None,
    } for r in (.10,.25,.50,.75,1.)}
    return report


def all_batch_accounting(rows):
    """New Phase 9 logs retain counts for every microbatch, not only samples."""
    from collections import Counter
    totals=Counter()
    for row in rows:
        totals.update({k:v for k,v in row.get('target_accounting',{}).items()
                       if k.startswith(('adaptive_','pcgrad_'))})
    result=dict(totals)
    n=totals['adaptive_microbatches']
    if n:
        result['adaptive_attenuated_fraction']=totals['adaptive_attenuated_batches']/n
        result['mean_effective_weights']={k.split('__',1)[1]:v/n for k,v in totals.items()
                                           if k.startswith('adaptive_weight_sum__')}
    n=totals['pcgrad_microbatches']
    if n:
        result['pcgrad_projected_batch_fraction']=totals['pcgrad_batches_with_projection']/n
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--models', nargs='+', default=['U5','U7'])
    p.add_argument('--ratio', type=float, default=.25)
    a=p.parse_args()
    if not 0 < a.ratio <= 1: p.error('ratio must be in (0, 1]')
    reports, flat = {}, []
    for model in a.models:
        path=a.run/'workflow'/model/'training_metrics.jsonl'
        if not path.is_file(): path=a.run/model/'training_metrics.jsonl'
        rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        epochs=[r for r in rows if r.get('task_gradient_diagnostics',{}).get('samples')]
        if not epochs: raise ValueError(f'No sampled gradients: {path}')
        samples=[s for r in epochs for s in r['task_gradient_diagnostics']['samples']]
        reports[model]={'source':str(path), 'overall':analyze(samples,a.ratio),
            'all_batch_accounting':all_batch_accounting(rows),
            'epochs':{str(r['epoch']):{**analyze(r['task_gradient_diagnostics']['samples'],a.ratio),
                                     'validation_micro_per':r.get('validation_micro_per')} for r in epochs}}
        for epoch, data in [('all', reports[model]['overall']), *reports[model]['epochs'].items()]:
            for pair, v in data['pairs'].items():
                flat.append(dict(model=model,epoch=epoch,pair=pair,count=v['count'],mean=v['mean'],negative_fraction=v['negative_fraction']))
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'gradient_analysis.json').write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')
    with (a.output/'gradient_conflicts.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)
    print(json.dumps({m:r['overall'] for m,r in reports.items()},indent=2,allow_nan=False))

if __name__=='__main__': main()
