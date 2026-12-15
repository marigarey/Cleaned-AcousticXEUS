#!/usr/bin/env python3
"""Matched residual and refined acoustic-boundary pilot, with historical decoder."""
import argparse
import fcntl
import json
import subprocess
import sys
from pathlib import Path

from phase3d_weight_sweep import PREP, FIT, call, check_receipt, digest, require, read_metrics
from phase3d_ablations import common_boundary_report
from phase3d_phonetic_followup import (score_rows, matched, bootstrap, fixed_decoder,
                                      write_csv, write_json)

NAMES = ('E0', 'E1', 'E2', 'E3', 'E4', 'E5')
PAIRS = (('E1','E0'), ('E2','E0'), ('E3','E2'), ('E3','E0'),
         ('E4','E1'), ('E4','E3'), ('E4','E0'), ('E5','E4'), ('E5','E0'))


def disjoint(output, sources):
    for source in sources:
        require(output != source and source not in output.parents and output not in source.parents,
                f'Output overlaps historical source: {source}')


def verify_preparation(run, ref):
    a, b = check_receipt(run, 'prepare'), check_receipt(ref, 'prepare')
    for k in ('records','dataset_fingerprint','partitions','training_frame_counts',
              'admission_vocabulary','admission_blank_id','articulatory_schema',
              'phase3b_cohort_sha256','held_out_languages'):
        require(a[k] == b[k], f'Cohort mismatch: {k}')
    require(not a['partitions'].get('protected'), 'Protected data refused')
    a,b = check_receipt(run,'extract')['codec'],check_receipt(ref,'extract')['codec']
    for k in ('identity','dtype','dimensions','vocabulary','blank_id'):
        require(a[k] == b[k], f'Codec mismatch: {k}')
    a,b = check_receipt(run,'normalize'),check_receipt(ref,'normalize')
    ignore = {'backbone_forward_counts','forward_calls_this_invocation'}
    require({k:v for k,v in a.items() if k not in ignore} ==
            {k:v for k,v in b.items() if k not in ignore}, 'Normalization mismatch')
    ready,old = check_receipt(run,'readiness'),check_receipt(ref,'readiness')['experiments']['D0']
    require(ready['ready'], 'New workflow not ready')
    for n in NAMES:
        for k in ('planned_optimizer_updates','batches_per_epoch','first_epoch_draws_by_cohort','training'):
            require(ready['experiments'][n][k] == old[k], f'Unmatched plan: {n}/{k}')


def verify_training(run, ref):
    import torch
    training = check_receipt(run,'train')['experiments']
    old = check_receipt(ref,'train')['experiments']['D0']
    require(set(training) == set(NAMES), 'Unexpected trained model set')
    anchor = torch.load(ref/'D0/checkpoints/initial.pt',map_location='cpu',weights_only=False)['model']
    capacity = None
    logs = read_metrics(run)
    result = []
    for n in NAMES:
        row = training[n]
        require(row['status']=='trained', f'Not trained: {n}')
        for k in ('optimizer_steps','epochs_completed','planned_batches_per_epoch','planned_optimizer_steps',
                  'sampling','admitted_training_examples_by_language','admitted_training_examples_by_cohort','rejected_ctc_targets'):
            require(row[k] == old[k], f'Unmatched training: {n}/{k}')
        state = torch.load(run/n/'checkpoints/initial.pt',map_location='cpu',weights_only=False)['model']
        keys = [k for k in anchor if k.startswith(('fusion.','ipa_head.'))]
        require(keys and all(k in state and torch.equal(state[k],anchor[k]) for k in keys), f'Unmatched base initialization: {n}')
        current = {k:v for k,v in state.items() if k.startswith('capacity.')}
        if n in ('E1','E4','E5'):
            require(current, f'Missing residual capacity: {n}')
            if capacity is None: capacity = current
            require(current.keys()==capacity.keys() and all(torch.equal(current[k],capacity[k]) for k in current), 'Residual initialization mismatch')
        else: require(not current, f'Unexpected capacity: {n}')
        epochs = [r for r in logs if r['experiment']==n and r['epoch']>0]
        require(len(epochs)==row['epochs_completed'], f'Incomplete epoch logs: {n}')
        counts = {k:sum(e.get('target_accounting',{}).get(k,0) for e in epochs) for k in ('boundary_targets','acoustic_boundary_targets','acoustic_boundary_reliability_support')}
        if n in ('E2','E3','E4','E5'):
            require(counts['acoustic_boundary_targets']>0 and counts['acoustic_boundary_reliability_support']>0, f'No actual pseudo support: {n}')
            samples = [s for e in epochs for s in e.get('task_gradient_diagnostics',{}).get('samples',[])]
            require(any(s['tasks']['acoustic_boundary']['status']=='ok' for s in samples), f'No valid acoustic boundary gradients: {n}')
        if n=='E5': require(counts['boundary_targets']>0, 'No actual verified support: E5')
        result.append(dict(model=n,updates=row['optimizer_steps'],best_epoch=row['best_epoch'],trainable_parameters=row['trainable_parameters'],**counts))
    return result


def evaluate_reports(output, config, historical, repetitions, seed):
    from src.evaluation.metrics import aggregate
    from src.phase3d.experiments import select
    run = output/'workflow'
    ev=check_receipt(run,'evaluate'); cal=check_receipt(run,'calibrate')
    require(ev['partition']=='development' and not ev['protected_evaluation_explicitly_enabled'], 'Protected evaluation refused')
    require(cal['partition']=='calibration', 'Wrong calibration partition')
    old_cal=check_receipt(historical,'calibrate')
    cal['experiments']['D0']=old_cal['experiments']['D0']
    groups={}
    for n in NAMES:
        g=ev['primary_greedy_results'][n]; c=ev['decoder_calibrated_results'].get(n)
        if c is None:
            p=cal['experiments'][n]['selected']
            require(p['decoder']=='greedy' and p['blank_bias']==0 and p['temperature']==1,'Missing calibrated prediction')
            c=g
        for d,r in [('greedy',g),('calibrated',c)]:
            groups[n,d]=score_rows(r['rows'])
    # Historical D0 policy, not tuned on development. fixed_decoder loads verified
    # checkpoints and cached neural representations, with no acoustic extraction.
    policies=list(fixed_decoder(output,config,NAMES,cal,groups))
    write_json(output/'decoder_policy.json',policies)
    rows=[]; comparisons=[]
    for d in ('greedy','calibrated','shared_d0'):
        common=set(r['utt_id'] for r in groups['E0',d])
        for n in NAMES:
            matched(groups[n,d],groups['E0',d])
            common &= {r['utt_id'] for r in groups[n,d] if r['fed'] is not None}
        require(bool(common),'No common feature support')
        for n in NAMES:
            a=aggregate(groups[n,d]); b=aggregate([r for r in groups[n,d] if r['utt_id'] in common])
            rows.append(dict(model=n,decoder=d,utterances=a['utterances'],reference_phones=a['reference_phones'],feature_utterances=a['feature_metric_utterances'],common_feature_utterances=len(common),**a['micro'],common_pfer=b['micro']['pfer']))
        for n,c in PAIRS:
            for m in ('per','pfer'):
                a,b=groups[n,d],groups[c,d]
                if m=='pfer': a,b=([r for r in x if r['utt_id'] in common] for x in (a,b))
                comparisons.append({**bootstrap(a,b,m,repetitions,seed),'candidate_model':n,'control_model':c,'decoder':d})
    write_csv(output/'recognition.csv',rows)
    write_csv(output/'paired_bootstrap.csv',comparisons)
    write_json(output/'verified_boundary_metrics.json',common_boundary_report(run,config,'cpu',NAMES,select(NAMES)))
    with (output/'scored_rows.jsonl').open('w') as f:
        for (n,d),values in groups.items():
            for r in values: f.write(json.dumps({**r,'model':n,'decoder':d},ensure_ascii=False,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('base-config','reference-run','output'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--device',default='cuda'); p.add_argument('--resume',action='store_true')
    p.add_argument('--plan-only',action='store_true'); p.add_argument('--repetitions',type=int,default=10000)
    p.add_argument('--bootstrap-seed',type=int,default=3301)
    args=p.parse_args(); repo=Path.cwd().resolve(); sys.path.insert(0,str(repo))
    from src.phase3d.workflow import Workflow
    from src.phase3d.experiments import select,RESIDUAL_MATRIX
    config,ref,output=(x.resolve() for x in (args.base_config,args.reference_run,args.output))
    require(args.repetitions>0,'Positive bootstrap repetitions required')
    pre=check_receipt(ref,'preflight')
    require(not pre['synthetic'] and not pre['protected_evaluation_enabled'],'Expected real development pilot')
    require(digest(config)==pre['config_sha256'] and args.device==pre['device'],'Use original ablation config and device')
    prep=check_receipt(ref,'prepare'); extract=check_receipt(ref,'extract')
    cohort=Path(prep['source_run']).resolve(); neural=Path(extract['neural_cache_reused']).resolve()
    disjoint(output,(ref,cohort,neural,repo))
    require(json.loads((ref/'deployment.json').read_text())['reference']=='B3','Expected historical B3 reference')
    check_receipt(ref,'train'); check_receipt(ref,'calibrate'); check_receipt(ref,'evaluate')
    settings=Workflow.load_workflow_config(config)
    require(select(NAMES,settings.get('experiments',{}))==RESIDUAL_MATRIX,'Unexpected follow-up overrides')
    require(settings['losses']['boundary_weight']>0 and settings['losses']['acoustic_boundary_weight']>0,'Boundary losses disabled')
    require(settings.get('boundary_teacher',{}).get('peak_selection',True),'Expected peak teacher')
    manifest=dict(models=list(NAMES),specs={n:s.to_dict() for n,s in RESIDUAL_MATRIX.items()},reference_run=str(ref),cohort_run=str(cohort),neural_run=str(neural),config_sha256=digest(config),device=args.device,bootstrap_repetitions=args.repetitions,bootstrap_seed=args.bootstrap_seed,refined_teacher_source='1ee42b8:results/boundary-teacher-refinement-v1/selected_configs.json:best_f1',refined_teacher=dict(smoothing_sec=.01,minimum_separation_sec=.03,peak_threshold=.25,target_width_sec=.02),combined_policy='agreement-gated overlap; verified labels unchanged',code={str(x.relative_to(repo)):digest(x) for x in [Path(__file__).resolve(),repo/'scripts/phase3d_weight_sweep.py',repo/'scripts/phase3d_ablations.py',repo/'scripts/phase3d_phonetic_followup.py',*sorted((repo/'src/phase3d').glob('*.py'))]})
    if args.plan_only: print(json.dumps(manifest,indent=2)); return
    output.mkdir(parents=True,exist_ok=args.resume)
    with (output/'experiment.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m=output/'manifest.json'
        if m.exists(): require(args.resume and json.loads(m.read_text())==manifest,'Manifest changed; use new output')
        else: write_json(m,manifest)
        run=output/'workflow'
        cmd=[sys.executable,'-m','src.phase3d.workflow','--config',config,'--mode','pilot','--device',args.device,'--reference','B3','--cohort-run',cohort,'--neural-run',neural,'--output',run,'--reviewed',*[a for n in NAMES for a in ('--experiment',n)]]
        historical_acoustic = check_receipt(ref, 'acoustic')
        if (historical_acoustic.get('examples', 0) > 0
                and historical_acoustic.get('streamed_examples') == 0
                and historical_acoustic.get('cache_hits', 0) + historical_acoustic.get('shards_written', 0) == historical_acoustic['examples']
                and (ref / 'acoustics').is_dir()):
            cmd += ['--acoustic-cache-dir', ref / 'acoustics']
        if args.resume: cmd.append('--resume')
        try:
            write_json(output/'status.json',dict(status='running',stage='preparation'))
            if not (args.resume and (run/'evaluate.json').is_file()):
                call(cmd+[a for stage in PREP for a in ('--stage',stage)],repo)
                verify_preparation(run,ref)
                write_json(output/'status.json',dict(status='running',stage='training_and_evaluation'))
                call(cmd+[a for stage in FIT for a in ('--stage',stage)],repo)
            verify_preparation(run,ref)
            write_csv(output/'training_summary.csv',verify_training(run,ref))
            write_json(output/'status.json',dict(status='running',stage='phonetic_and_boundary_reports'))
            evaluate_reports(output,config,ref,args.repetitions,args.bootstrap_seed)
            write_json(output/'status.json',dict(status='complete',models=len(NAMES),evaluations=18,development_only=True,warning='Exploratory single-seed matched pilot; nominal cluster intervals'))
        except Exception as exc:
            write_json(output/'status.json',dict(status='failed',error=str(exc))); raise
    print(f'Completed: {output}',flush=True)


if __name__=='__main__': main()
