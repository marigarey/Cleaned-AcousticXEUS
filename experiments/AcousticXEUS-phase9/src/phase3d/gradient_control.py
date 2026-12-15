"""Per-microbatch gradient surgery on shared adapters only.

The ordinary weighted objective still trains task-specific heads. Corrections
are added before optimizer clipping/stepping and divided by the accumulation
window, never applied to gradients from earlier microbatches.
"""
from __future__ import annotations

import random
import torch

SUPPORT = {
    'ctc': ('ctc_targets',),
    'articulatory': ('articulatory_targets',),
    'boundary': ('boundary_targets',),
    'acoustic': ('acoustic_targets', 'acoustic_reliability_support'),
    'acoustic_boundary': ('acoustic_boundary_targets', 'acoustic_boundary_reliability_support'),
}


def project_gradients(vectors, *, mode, seed=0):
    """Return projected task vectors and counts; sum aggregation is intentional.

    pcgrad: symmetric randomized-order pairwise projection against original
    gradients (Yu et al.). pcgrad_ctc: only project auxiliaries against CTC.
    The latter leaves the primary gradient intact and is a distinct ablation.
    """
    if mode not in {'pcgrad','pcgrad_ctc'}:
        raise ValueError(f'Unknown projection mode {mode}')
    rng = random.Random(seed)
    out = {name: value.clone() for name,value in vectors.items()}
    tested = projected = 0
    for name, value in out.items():
        if mode == 'pcgrad_ctc':
            others = ['ctc'] if name != 'ctc' and 'ctc' in vectors else []
        else:
            others = sorted(set(vectors)-{name})
            rng.shuffle(others)
        for other in others:
            reference = vectors[other]
            denom = torch.dot(reference,reference)
            if not bool(denom > 0):
                continue
            tested += 1
            dot = torch.dot(value,reference)
            if bool(dot < 0):
                value.sub_(reference * (dot/denom))
                projected += 1
    return out, tested, projected


def pcgrad_correction(model, losses, weights, *, mode, seed):
    named = [(name,p) for name,p in model.named_parameters()
             if p.requires_grad and name.startswith(('fusion.','capacity.'))]
    if not named:
        raise ValueError('No trainable shared adapter parameters for PCGrad')
    params = [p for _,p in named]
    vectors = {}
    for task, support in SUPPORT.items():
        weight = 1.0 if task=='ctc' else float(weights.get(task,0))
        if not weight or not all(float(losses.get(k,0)) > 0 for k in support):
            continue
        value = losses[task]*weight
        if not value.requires_grad:
            continue
        gradients = torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
        if not any(g is not None for g in gradients):
            continue
        vector = torch.cat([(torch.zeros_like(p) if g is None else g.detach()).reshape(-1).to(torch.float64)
                            for p,g in zip(params,gradients,strict=True)])
        if not bool(torch.isfinite(vector).all()):
            raise RuntimeError(f'Nonfinite shared gradient: {task}')
        if bool(torch.any(vector != 0)):
            vectors[task]=vector
    accounting = {'pcgrad_microbatches':1,'pcgrad_pairs_tested':0,'pcgrad_pairs_projected':0,
                  'pcgrad_batches_with_projection':0,'pcgrad_batches_without_ctc':int('ctc' not in vectors)}
    if len(vectors)<2:
        return [],accounting
    projected,tested,count=project_gradients(vectors,mode=mode,seed=seed)
    accounting.update(pcgrad_pairs_tested=tested,pcgrad_pairs_projected=count,
                      pcgrad_batches_with_projection=int(count>0))
    if not count:
        return [],accounting
    delta=sum(projected.values())-sum(vectors.values())
    if not bool(torch.isfinite(delta).all()):
        raise RuntimeError('Nonfinite PCGrad correction')
    parts=delta.split([p.numel() for p in params])
    return [(p,part.reshape_as(p).to(dtype=p.dtype)) for p,part in zip(params,parts,strict=True)], accounting


@torch.no_grad()
def apply_correction(correction, group_size):
    if group_size < 1:
        raise ValueError('Invalid gradient accumulation divisor')
    for param,delta in correction:
        if not bool(torch.any(delta != 0)):
            continue
        if param.grad is None:
            param.grad=delta.clone().div_(group_size)
        else:
            param.grad.add_(delta,alpha=1.0/group_size)


def prepare(model, losses, weights, *, mode, ratio, batch_index, optimizer_updates, seed):
    if mode in {'pcgrad','pcgrad_ctc'}:
        correction, accounting=pcgrad_correction(model,losses,weights,mode=mode,
            seed=int(seed)*1000003+int(optimizer_updates)*1009+int(batch_index))
        return losses,None,correction,accounting
    if mode in {'global','independent'}:
        from .weighting import adaptive
        result,sample,accounting=adaptive(model,losses,weights,mode=mode,ratio=ratio,
            batch_index=batch_index,optimizer_updates=optimizer_updates)
        return result,sample,[],accounting
    raise ValueError(f'Unknown gradient control mode: {mode}')
