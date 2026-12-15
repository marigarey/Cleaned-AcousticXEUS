"""CTC-anchored per-microbatch auxiliary gradient budgets."""
from __future__ import annotations
import math
from .adaptive import budget_weights
from .gradient_diagnostics import measure


def effective_weights(weights,sample,*,mode,ratio):
    if mode not in {'global','independent'}:
        raise ValueError(f'Unknown adaptive weighting mode {mode}')
    if not math.isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError('Gradient budget must lie in (0, 1]')
    for name,entry in sample['tasks'].items():
        if entry['status']=='nonfinite_gradient' and (name=='ctc' or weights.get(name,0)>0):
            raise RuntimeError(f'Nonfinite shared gradient: {name}')
    if mode=='global':
        return budget_weights(weights,sample,ratio=ratio)
    # Equal reserved shares among enabled objectives. A weak or unsupported
    # objective never consumes another task's reserved budget. This preserves
    # small boundary weights when reconstruction gradients dominate.
    effective=dict(weights)
    ctc=sample['tasks']['ctc']
    enabled=[name for name,w in weights.items() if w>0]
    if ctc['status']!='ok' or not enabled:
        return effective
    share=ratio*ctc['raw_norm']/len(enabled)
    for name in enabled:
        entry=sample['tasks'][name]
        if entry['status']=='ok' and entry['raw_norm']>0:
            effective[name]=min(weights[name],share/entry['raw_norm'])
    return effective


def adaptive(model,losses,weights,*,mode,ratio,batch_index,optimizer_updates):
    sample=measure(model,losses,weights,batch_index=batch_index,optimizer_updates=optimizer_updates)
    effective=effective_weights(weights,sample,mode=mode,ratio=ratio)
    result=dict(losses);total=losses['ctc'];ctc=sample['tasks']['ctc']
    accounting={'adaptive_microbatches':1,'adaptive_ctc_supported_batches':int(ctc['status']=='ok'),
                'adaptive_attenuated_batches':int(any(effective[n]<w-1e-12 for n,w in weights.items()))}
    for name,weight in effective.items():
        value=losses[name]*weight
        result['weighted_'+name]=value;total=total+value
        entry=sample['tasks'][name];entry['base_weight']=weights[name];entry['weight']=weight
        if entry['raw_norm'] is not None:
            entry['weighted_norm']=weight*entry['raw_norm']
            entry['weighted_to_ctc_ratio']=entry['weighted_norm']/ctc['raw_norm'] if ctc['raw_norm'] else None
        if weights[name]>0:
            accounting['adaptive_weight_sum__'+name]=weight
            accounting['adaptive_attenuated__'+name]=int(weight<weights[name]-1e-12)
            accounting['adaptive_supported__'+name]=int(entry['status']=='ok')
    result['total']=result['supervised']=total
    if not bool(total.isfinite()):raise RuntimeError('Nonfinite adaptive objective')
    sample['adaptive_mode']=mode;sample['gradient_budget_ratio']=ratio
    return result,sample,accounting
