"""Opt-in residual/boundary follow-up; no change to historical D arms."""
from dataclasses import replace

import numpy as np
import torch

from .boundary import AcousticBoundaryTeacher


def refined_teacher(base):
    # Training-selected best_f1 from acoustic-supervision-audit commit 1ee42b8.
    # Preserve the audited 20 ms target width and original cue weights.
    return AcousticBoundaryTeacher(replace(base, smoothing_sec=0.010,
                                           minimum_separation_sec=0.030,
                                           peak_threshold=0.25,
                                           target_width_sec=0.020))


def initialize_refinement(model, extra, seed):
    # Isolate capacity initialization from the RNG consumed by auxiliary heads.
    # All residual arms share the same initial tensors; final layer is zero.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed) + 1701)
        model.match_capacity(extra)


def audit_training_support(dataset, *, combined=False):
    counts = dict(examples=0, annotated=0, pseudo=0, pseudo_positive=0,
                  pseudo_negative=0, overlap=0, overlap_positive=0,
                  reliability_support=0.0)
    for i in range(len(dataset)):
        item = dataset[i]
        if item['ctc_rejection'] is not None:
            continue
        target = item['targets']
        mask = np.asarray(item['valid_mask'], dtype=bool)
        verified = np.asarray(target['boundary'])
        pseudo = np.asarray(target['acoustic_boundary'])
        reliability = np.asarray(target['acoustic_boundary_reliability'])
        a = mask & np.isfinite(verified)
        p = mask & np.isfinite(pseudo) & (reliability > 0)
        overlap = a & p
        if np.any(overlap & ((verified >= .5) != (pseudo >= .5))):
            raise ValueError('Conflicting verified/pseudo boundary targets')
        counts['examples'] += 1
        counts['annotated'] += int(a.sum())
        counts['pseudo'] += int(p.sum())
        counts['pseudo_positive'] += int((p & (pseudo >= .5)).sum())
        counts['pseudo_negative'] += int((p & (pseudo < .5)).sum())
        counts['overlap'] += int(overlap.sum())
        counts['overlap_positive'] += int((overlap & (pseudo >= .5)).sum())
        counts['reliability_support'] += float(reliability[p].sum())
    if not counts['examples'] or not counts['pseudo'] or not counts['reliability_support']:
        raise ValueError(f'No admitted acoustic boundary support: {counts}')
    if not counts['pseudo_positive']:
        raise ValueError(f'No positive pseudo boundary targets: {counts}')
    if combined and (not counts['annotated'] or not counts['overlap']):
        raise ValueError(f'Combined supervision lacks verified/overlap support: {counts}')
    return counts
