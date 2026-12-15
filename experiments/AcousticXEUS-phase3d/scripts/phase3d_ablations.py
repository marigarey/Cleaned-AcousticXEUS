#!/usr/bin/env python3
"""Matched Phase 3D feature and boundary pilots; no remote writes."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from phase3d_weight_sweep import (PREP, FIT, call, check_receipt, digest,
                                  read_json, read_metrics, require, assert_matched)

CORE = ('D0', 'D1', 'D2', 'D3', 'D4', 'D5', 'D11', 'D12', 'D13',
        'D6', 'D7', 'D8', 'D9', 'D-shuffled', 'D-pm')
GROUPS = ('pitch', 'formants', 'spectral', 'energy', 'harmonicity', 'temporal')
LEAVE_OUT = ('D0', 'D5', 'D-shuffled', *(f'D-minus-{g}' for g in GROUPS))
TASKS = ('acoustic', 'boundary', 'acoustic_boundary', 'articulatory')
PLAN_FIELDS = ('planned_batches_per_epoch', 'planned_optimizer_steps', 'sampling',
               'admitted_training_examples_by_language',
               'admitted_training_examples_by_cohort', 'rejected_ctc_targets')


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def write_csv(path, rows):
    require(bool(rows), f'Empty report: {path}')
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def validate_preparation(run, reference, names):
    # The existing check compares the frozen cohort, neural codec and normalization.
    assert_matched(run, reference)
    ready = check_receipt(run, 'readiness')['experiments']
    old = check_receipt(reference, 'readiness')['experiments']['D0']
    for name in names:
        for field in ('planned_optimizer_updates', 'batches_per_epoch',
                      'first_epoch_draws_by_cohort', 'training'):
            require(ready[name][field] == old[field], f'Unmatched plan: {name}/{field}')


def expected_weights(spec, losses):
    mode = spec.boundary_supervision
    return {'acoustic': losses['acoustic_weight'] if spec.groups else 0.,
            'boundary': losses['boundary_weight'] if mode in ('annotated', 'combined') else 0.,
            'acoustic_boundary': losses['acoustic_boundary_weight'] if mode in ('acoustic', 'combined') else 0.,
            'articulatory': losses['articulatory_weight'] if spec.articulatory else 0.}


def summarize(run, reference, names, specs, losses):
    import torch
    training = check_receipt(run, 'train')['experiments']
    original = check_receipt(reference, 'train')['experiments']['D0']
    evaluation = check_receipt(run, 'evaluate')
    require(evaluation['partition'] == 'development' and
            not evaluation['protected_evaluation_explicitly_enabled'], 'Not development-only')
    calibration = check_receipt(run, 'calibrate')['experiments']
    logs = read_metrics(run)
    anchor = torch.load(reference / 'D0/checkpoints/initial.pt', map_location='cpu', weights_only=False)['model']
    metrics, diagnostics, detailed = [], [], {}
    decoded = {}
    for name in names:
        row = training[name]
        for field in PLAN_FIELDS:
            require(row[field] == original[field], f'Unmatched training: {name}/{field}')
        require(row['optimizer_steps'] == original['optimizer_steps'] and
                row['epochs_completed'] == original['epochs_completed'], f'Unmatched actual budget: {name}')
        initial = torch.load(run / name / 'checkpoints/initial.pt', map_location='cpu', weights_only=False)['model']
        # D-pm deliberately modifies capacity; all other arms must share the same
        # initial fusion and recognition tensors. Extra auxiliary heads are allowed.
        if name != 'D-pm':
            keys = [key for key in anchor if key.startswith(('fusion.', 'ipa_head.'))]
            require(keys and all(key in initial and torch.equal(anchor[key], initial[key]) for key in keys),
                    f'Unmatched shared initialization: {name}')
        epochs = [r for r in logs if r['experiment'] == name and r['epoch'] > 0]
        require(len(epochs) == row['epochs_completed'], f'Missing epoch logs: {name}')
        samples = [s for e in epochs for s in e.get('task_gradient_diagnostics', {}).get('samples', [])]
        require(samples and all(e.get('task_gradient_diagnostics', {}).get('samples') for e in epochs),
                f'Missing diagnostics: {name}')
        weights = expected_weights(specs[name], losses)
        for task in TASKS:
            entries = [s['tasks'][task] for s in samples]
            require(all(e['weight'] == weights[task] for e in entries), f'Weight mismatch: {name}/{task}')
            ratios = [e['weighted_to_ctc_ratio'] for e in entries if e['weighted_to_ctc_ratio'] is not None]
            cosines = [s['cosines'][f'ctc__{task}'] for s in samples if s['cosines'][f'ctc__{task}'] is not None]
            status = Counter(e['status'] for e in entries)
            diagnostics.append({'model': name, 'task': task, 'weight': weights[task],
                'samples': len(samples), 'valid_ratios': len(ratios), 'valid_cosines': len(cosines),
                'median_gradient_ratio': statistics.median(ratios) if ratios else None,
                'mean_cosine': statistics.fmean(cosines) if cosines else None,
                'negative_cosine_fraction': sum(c < 0 for c in cosines) / len(cosines) if cosines else None,
                'status_counts': json.dumps(status, sort_keys=True),
                'sampled_support': json.dumps({k: sum(e['support'][k] or 0 for e in entries)
                    for k in entries[0]['support']}, sort_keys=True)})
        greedy = evaluation['primary_greedy_results'][name]
        calibrated = evaluation['decoder_calibrated_results'].get(name)
        if calibrated is None:
            dec = calibration[name]['selected']
            require(dec['decoder'] == 'greedy' and dec['blank_bias'] == 0 and dec['temperature'] == 1,
                    f'Missing calibrated results: {name}')
            calibrated = greedy
        for decoder, result in [('greedy', greedy), ('calibrated', calibrated)]:
            decoded[name, decoder] = result['rows']
            micro = result['summary']['micro']
            metrics.append({'model': name, 'decoder': decoder, 'groups': '+'.join(specs[name].groups),
                'boundary_mode': specs[name].boundary_supervision, 'shuffled': specs[name].shuffle,
                'updates': row['optimizer_steps'], 'best_epoch': row['best_epoch'],
                'trainable_parameters': row['trainable_parameters'],
                'acoustic_targets': sum(e.get('target_accounting', {}).get('acoustic_targets', 0) for e in epochs),
                'annotated_boundary_targets': sum(e.get('target_accounting', {}).get('boundary_targets', 0) for e in epochs),
                'pseudo_boundary_targets': sum(e.get('target_accounting', {}).get('acoustic_boundary_targets', 0) for e in epochs),
                **{k: micro.get(k) for k in ('per', 'pfer', 'fed', 'deletion_rate', 'insertion_rate', 'substitution_rate')}})
        detailed[name] = {k: greedy.get(k) for k in ('acoustic_reconstruction', 'boundary',
                                                    'acoustic_boundary_distillation')}
    from src.phase3d.evaluation import paired
    pairs = [(name, 'D0') for name in names if name != 'D0']
    pairs += [('D5', 'D-shuffled')]
    if 'D8' in names:
        pairs += [('D8', 'D6'), ('D8', 'D7'), ('D9', 'D5'), ('D9', 'D8')]
    pairs += [('D5', name) for name in names if name.startswith('D-minus-')]
    comparisons = []
    for decoder in ('greedy', 'calibrated'):
        for left, right in pairs:
            result = paired(decoded[left, decoder], decoded[right, decoder], repetitions=2000, seed=3301)
            for metric, effect in result.items():
                comparisons.append({'decoder': decoder, 'candidate': left, 'control': right,
                                    'metric': metric, 'effect': effect})
    return metrics, diagnostics, detailed, comparisons


def common_boundary_report(run, config, device, names, specs):
    """Use unmodified verified labels for ALL boundary arms, including D7."""
    import numpy as np
    import torch
    from src.phase3b.data import collate_sequences, forward_batch
    from src.phase3b.evaluation import _to_device
    from src.phase3d.evaluation import boundary_event_metrics
    from src.phase3d.post_training import PostTrainingWorkflow, _historical_receipts
    _historical_receipts(run)
    wf = PostTrainingWorkflow(SimpleNamespace(config=config, mode='pilot', device=device,
                              neural_run=None, phase3a_artifact_dir=None), run)
    dataset = wf._dataset('development')  # no experiment: original annotation mask
    reports = []
    for name in names:
        if specs[name].boundary_supervision == 'none':
            continue
        model = wf._load_model(name).to(device).eval()
        frame = Counter(); events = Counter(); scored = []
        with torch.inference_mode():
            for item in dataset:
                target = item['targets'].get('boundary')
                if target is None:
                    continue
                target = np.asarray(target)
                keep = np.asarray(item['valid_mask'], dtype=bool) & np.isfinite(target)
                if not keep.any():
                    continue
                batch = _to_device(collate_sequences([item], inference=True), device)
                probs = forward_batch(model, batch)['boundary_logits'][0].sigmoid().cpu().numpy()
                require(probs.shape == target.shape and np.isfinite(probs[keep]).all(), 'Invalid boundary logits')
                predicted, positive = probs[keep] >= .5, target[keep] >= .5
                frame.update(tp=int((predicted & positive).sum()), fp=int((predicted & ~positive).sum()),
                             fn=int((~predicted & positive).sum()), frames=int(keep.sum()))
                times = np.asarray(item['timestamps'])
                intervals = sorted((v for v in item['record']['intervals'] if
                                    v.get('kind', 'known') == 'known' and v.get('phone')),
                                   key=lambda v: v['start_sec'])
                refs = [float(b['start_sec']) for a,b in zip(intervals, intervals[1:])
                        if abs(float(a['end_sec']) - float(b['start_sec'])) <= 1e-6]
                # Only evaluate reference events near a verified, usable frame.
                refs = [t for t in refs if np.min(np.abs(times[keep] - t)) <= .02]
                result = boundary_event_metrics(np.where(keep, probs, np.nan), times, refs)
                events['predicted'] += result['predicted_events']; events['reference'] += result['reference_events']
                for ms in (10, 20, 40):
                    events[f'tp{ms}'] += result[f'within_{ms}ms']['true_positives']
                scored.append(item['utt_id'])
        require(len(scored) == len(set(scored)), 'Duplicate boundary IDs')
        if reports:
            require(scored == reports[0]['utterance_ids'], 'Boundary evaluation cohort differs')
        def f1(tp, fp, fn):
            return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
        report = {'model': name, 'utterance_ids': scored, 'frame_counts': dict(frame),
                  'frame_f1': f1(frame['tp'], frame['fp'], frame['fn']), 'event_counts': dict(events),
                  'threshold': .5, 'status': 'scored' if scored else 'no_verified_support'}
        for ms in (10,20,40):
            tp = events[f'tp{ms}']
            report[f'event_f1_{ms}ms'] = f1(tp, events['predicted']-tp, events['reference']-tp) if events['reference'] else None
        reports.append(report)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-config', type=Path, required=True)
    parser.add_argument('--reference-run', type=Path, required=True, help='Original 0.02 diagnostic pilot')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--suite', choices=('core','leave-out'), default='core')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    repo = Path.cwd().resolve(); sys.path.insert(0, str(repo))
    from src.phase3d.experiments import MATRIX, select
    from src.phase3d.workflow import Workflow
    config, reference, output = (p.resolve() for p in (args.base_config, args.reference_run, args.output))
    pre = check_receipt(reference, 'preflight')
    require(not pre['synthetic'] and not pre['protected_evaluation_enabled'], 'Real nonprotected reference required')
    require(pre['device'] == args.device and digest(config) == pre['config_sha256'], 'Use original diagnostic config and device')
    settings = Workflow.load_workflow_config(config)
    losses = settings['losses']
    require(all(losses.get(k) == v for k,v in {'acoustic_weight':.02,'boundary_weight':.05,'acoustic_boundary_weight':.02,'articulatory_weight':.1}.items()), 'Fixed historical weights required')
    names = CORE if args.suite == 'core' else LEAVE_OUT
    specs = select(names, settings.get('experiments', {}))
    require(all(specs[name] == MATRIX[name] for name in names), 'Unexpected experiment override')
    require(all(not s.include_unannotated and s.normalization == 'standard' for s in specs.values()), 'Unmatched admission or normalization')
    for name in names:
        opt = {**settings['training'], **settings.get('pilot', {}), **settings.get('selection', {}),
               **settings.get('optimization', {}).get('strategies', {}).get('replacement', {}),
               **settings.get('optimization', {}).get('experiments', {}).get(name, {})}
        require(opt.get('gradient_diagnostics') is True and opt.get('gradient_diagnostics_interval') == 5 and
                opt.get('gradient_diagnostics_max_batches') == 16, f'Historical diagnostic settings required: {name}')
    prepared, extracted = (check_receipt(reference, s) for s in ('prepare','extract'))
    cohort = Path(prepared['source_run']).resolve(); neural = Path(extracted['neural_cache_reused']).resolve()
    for source in (reference, cohort, neural):
        require(output != source and source not in output.parents and output not in source.parents, 'Output overlaps source')
    require(read_json(reference / 'deployment.json')['reference'] == 'B3', 'Expected B3 reference')
    manifest = {'suite': args.suite, 'models': list(names), 'specs': {k:v.to_dict() for k,v in specs.items()},
                'config_sha256': digest(config), 'reference_run': str(reference), 'cohort_run': str(cohort),
                'neural_run': str(neural), 'device': args.device, 'losses': losses,
                'git_commit': subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(),
                'script_sha256': digest(Path(__file__))}
    if args.plan_only:
        print(json.dumps(manifest, indent=2)); return
    output.mkdir(parents=True, exist_ok=args.resume)
    with (output/'ablation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        mp = output/'ablation_manifest.json'
        if mp.exists():
            require(args.resume and read_json(mp) == json.loads(json.dumps(manifest)), 'Manifest changed; use fresh output')
        else:
            require(not (output/'workflow').exists(), 'Missing manifest for existing run')
            write_json(mp, manifest)
        run = output/'workflow'
        cmd = [sys.executable,'-m','src.phase3d.workflow','--config',config,'--mode','pilot','--device',args.device,
               '--reference','B3','--cohort-run',cohort,'--neural-run',neural,'--output',run,'--reviewed',
               *[a for name in names for a in ('--experiment',name)]]
        if args.resume: cmd.append('--resume')
        if not (args.resume and (run/'evaluate.json').exists()):
            call(cmd+[a for stage in PREP for a in ('--stage',stage)], repo)
            validate_preparation(run, reference, names)
            call(cmd+[a for stage in FIT for a in ('--stage',stage)], repo)
        validate_preparation(run, reference, names)
        rows, gradients, details, comparisons = summarize(run, reference, names, specs, losses)
        write_csv(output/'ablation_summary.csv', rows)
        write_csv(output/'gradient_summary.csv', gradients)
        write_json(output/'auxiliary_metrics.json', details)
        write_json(output/'paired_comparisons.json', comparisons)
        if args.suite == 'core':
            write_json(output/'verified_boundary_metrics.json', common_boundary_report(run,config,args.device,names,specs))
        write_json(output/'status.json', {'status':'complete','suite':args.suite,'development_only':True,
                  'warning':'Single-seed exploratory comparisons; auxiliary heads and effective gradient scales can differ.'})
        print(f'Completed: {output}', flush=True)


if __name__ == '__main__':
    main()
