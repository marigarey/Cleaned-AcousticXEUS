#!/usr/bin/env python3
"""Development-only Phase 9 experiments using the historical Phase 7 cohort."""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from phase3d_weight_sweep import PREP,FIT,check_receipt,digest,require
from phase7_unified import validate_source

SUITES={'pcgrad':'phase9_pcgrad','budget':'phase9_budget','independent':'phase9_independent','fusion':'phase9_fusion'}


def write_json(path, value):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else x.item())+'\n')
    tmp.replace(path)


def write_csv(path, rows):
    require(bool(rows),'No rows to report')
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)


def register(arms):
    from src.phase3d.experiments import MATRIX,Experiment,ALL
    from src.phase3d.reliability import VARIANTS
    for name,arm in arms.items():
        require(arm.backbone in {'u5','b2'},'Unexpected backbone')
        spec=Experiment(ALL if arm.reconstruction else (),
                        boundary_supervision='acoustic' if arm.boundary else 'none',shuffle=arm.shuffle)
        if arm.absolute:
            # Keep the experiment identity separate from its raw control.
            parent=next((n for n,a in arms.items() if a==replace(arm,absolute=False)),None)
            require(parent is not None,f'No raw-reliability control for {name}')
            variant=(parent,'raw_absolute','original')
            require(name not in VARIANTS or VARIANTS[name]==variant,f'Variant collision: {name}')
            VARIANTS[name]=variant
        else:
            require(name not in MATRIX or MATRIX[name]==spec,f'Experiment collision: {name}')
            MATRIX[name]=spec


def workflow_class(arms, weight, code_id):
    register(arms)
    from src.phase3d.workflow import Workflow
    from src.phase3b.experiments import EXPERIMENTS
    from src.artifacts import sha256_json
    class ExperimentWorkflow(Workflow):
        def __init__(self,args):
            super().__init__(args)
            self.selected={n:replace(EXPERIMENTS['B2'],experiment_id=n,
                representations=('12',) if arms[n].backbone=='b2' else ('frontend','12'),
                fusion_method='concat' if arms[n].backbone=='b2' else 'gated',
                known_span_training=arms[n].spans,head_strategy='replacement',
                articulatory=False,boundary=spec.boundary) for n,spec in self.selected.items()}
            self.code_sha256=sha256_json([self.code_sha256,code_id])
            self.acoustic_identity['implementation']=self.code_sha256
            self.external_identity.append(['phase9', {n:asdict(a) for n,a in arms.items()},weight,code_id])
        def _optimization_settings(self,spec):
            result=super()._optimization_settings(spec)
            arm=arms[spec.experiment_id]
            result.update(acoustic_weight=weight if arm.reconstruction else 0.0,
                          gradient_diagnostics=True,gradient_diagnostics_interval=5,
                          gradient_diagnostics_max_batches=16,adaptive_loss_weighting=False)
            if arm.gradient:
                result.update(phase9_gradient_control=arm.gradient,phase9_gradient_ratio=arm.ratio)
            return result
    return ExperimentWorkflow


def verify_controls(run, arms, training, readiness):
    import torch
    initial={n:torch.load(run/n/'checkpoints/initial.pt',map_location='cpu',weights_only=False)['model'] for n in arms}
    for n,a in arms.items():
        require(training[n]['optimizer_steps']==readiness[n]['planned_optimizer_updates'],f'Incomplete update budget: {n}')
        for m,b in arms.items():
            if a.spans==b.spans:
                for key in ('training','batches_per_epoch','planned_optimizer_updates','first_epoch_draws_by_cohort'):
                    require(readiness[n][key]==readiness[m][key],f'Matched training plan differs: {n}/{m}/{key}')
                require(training[n]['optimizer_steps']==training[m]['optimizer_steps'],f'Update mismatch: {n}/{m}')
            if a.backbone==b.backbone:
                keys=[k for k in initial[n] if k.startswith(('fusion.','ipa_head.'))]
                require(keys and all(k in initial[m] and torch.equal(initial[n][k],initial[m][k]) for k in keys),f'Neural initialization differs: {n}/{m}')
            if replace(a,gradient='',ratio=.25)==replace(b,gradient='',ratio=.25):
                require(initial[n].keys()==initial[m].keys() and all(torch.equal(v,initial[m][k]) for k,v in initial[n].items()),f'Full initialization differs: {n}/{m}')
                require(training[n]['trainable_parameters']==training[m]['trainable_parameters'],f'Parameter mismatch: {n}/{m}')


def report(run,output,arms,pairs):
    from src.evaluation.required_metrics import ensure_phonetic_metrics
    from src.phase3c.evaluation import paired,summarize
    evaluation=check_receipt(run,'evaluate')
    require(evaluation['partition']=='development' and not evaluation['protected_evaluation_explicitly_enabled'],'Development-only evaluation required')
    training=check_receipt(run,'train')['experiments']
    readiness=check_receipt(run,'readiness')['experiments']
    calibration=check_receipt(run,'calibrate')['experiments']
    verify_controls(run,arms,training,readiness)
    results={}
    for name in arms:
        greedy=evaluation['primary_greedy_results'][name]
        calibrated=evaluation['decoder_calibrated_results'].get(name)
        if calibrated is None:
            selected=calibration[name]['selected']
            require(selected['decoder']=='greedy' and selected['blank_bias']==0 and selected['temperature']==1,f'Missing calibrated predictions: {name}')
            calibrated=greedy
        results[name,'greedy']=ensure_phonetic_metrics(greedy)
        results[name,'calibrated']=ensure_phonetic_metrics(calibrated)
    # Enforce identical references and recording clusters for all comparisons.
    reference=None; common=None
    for key,result in results.items():
        rows=result['rows']
        index={r['utt_id']:(r['reference_tokens'],r['recording_cluster']) for r in rows}
        require(len(index)==len(rows),f'Duplicate utterances: {key}')
        if reference is None: reference=index
        else: require(reference==index,f'Evaluation cohort differs: {key}')
        valid={r['utt_id'] for r in rows if r['fed'] is not None and r['reference_phone_count']>0}
        common=valid if common is None else common & valid
    require(bool(common),'No shared feature-scorable cohort; do not report incomplete metrics')
    summary_rows=[]; common_rows=[]; coverage={}; effects=[]
    for (name,decoder),result in results.items():
        arm=arms[name]; rows=result['rows']; s=result['summary']; c=summarize([r for r in rows if r['utt_id'] in common])
        for metric in ('per','pfer','fed'):
            require(c['micro'][metric] is not None and math.isfinite(c['micro'][metric]),f'Invalid common-cohort {metric}: {name}/{decoder}')
        shared=dict(model=name,decoder=decoder,spans=arm.spans,backbone=arm.backbone,
                    gradient=arm.gradient or 'fixed',gradient_ratio=arm.ratio if arm.gradient in {'global','independent'} else None,
                    updates=training[name]['optimizer_steps'],parameters=training[name]['trainable_parameters'],best_epoch=training[name]['best_epoch'])
        summary_rows.append({**shared,**s['micro'],'utterances':len(rows),'feature_metric_utterances':s['feature_metric_utterances'],
                             'feature_coverage':s['feature_metric_utterances']/len(rows),'reference_phones':s['reference_phones'],
                             'feature_reference_phones':sum(r['reference_phone_count'] for r in rows if r['fed'] is not None)})
        common_rows.append({**shared,**c['micro'],'utterances':len(common),'reference_phones':c['reference_phones']})
        coverage[f'{name}__{decoder}']=s['feature_coverage']
    for decoder in ('greedy','calibrated'):
        for candidate,control in pairs:
            left=results[candidate,decoder]['rows']; right=results[control,decoder]['rows']
            comparison=paired(left,right,repetitions=2000,seed=3301)
            common_comparison=comparison if len(common)==len(reference) else paired(
                [r for r in left if r['utt_id'] in common], [r for r in right if r['utt_id'] in common],
                repetitions=2000,seed=3301)
            require(all(common_comparison[k]['difference'] is not None for k in ('per','pfer','fed')),'Missing paired primary metric')
            effects.append(dict(decoder=decoder,candidate=candidate,control=control,
                                matched_training_schedule=arms[candidate].spans==arms[control].spans,
                                effects=comparison,common_cohort_effects=common_comparison))
    write_csv(output/'summary.csv',summary_rows)
    write_csv(output/'phonetic_common_cohort.csv',common_rows)
    write_json(output/'feature_coverage.json',coverage)
    write_json(output/'paired.json',effects)
    return {'evaluation_utterances':len(reference),'common_feature_utterances':len(common)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',choices=SUITES,required=True)
    for key in ('base-config','reference-run','calibration-run','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--acoustic-weight',type=float,default=.5,choices=(.02,.1,.5,1.0))
    p.add_argument('--reuse-neural',action='store_true');p.add_argument('--execute',action='store_true');p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    suite=importlib.import_module(SUITES[a.suite]);arms,pairs=suite.ARMS,suite.PAIRS
    require(all(c in arms and b in arms and c!=b for c,b in pairs),'Invalid comparison matrix')
    config,reference,calibration,output=(getattr(a,k).resolve() for k in ('base_config','reference_run','calibration_run','output'))
    require(ROOT in config.parents,'Copy historical config into this worktree, preserving paths')
    prepared,extracted,mapping=validate_source(reference,config,calibration,a.device)
    cohort=Path(prepared['source_run']).resolve()
    neural=Path(extracted['neural_cache_reused']).resolve() if a.reuse_neural else None
    for source in (ROOT,reference,calibration,cohort,*([neural] if neural else [])):
        require(output!=source and source not in output.parents and output not in source.parents,'Output overlaps input/worktree')
    code_paths=[Path(__file__),Path(suite.__file__),ROOT/'scripts/phase9_suite.py',ROOT/'scripts/phase7_unified.py',
        ROOT/'src/phase3b/training.py',ROOT/'src/phase3d/gradient_control.py',ROOT/'src/evaluation/required_metrics.py',
        ROOT/'src/evaluation/metrics.py',ROOT/'src/phase3c/evaluation.py',
        ROOT/'src/phase3d/gradient_diagnostics.py',ROOT/'src/phase3d/adaptive.py',
        ROOT/'src/phase3d/data.py',ROOT/'src/phase3d/reliability.py']
    if any(arm.gradient in {'global','independent'} for arm in arms.values()): code_paths.append(ROOT/'src/phase3d/weighting.py')
    from src.artifacts import sha256_json
    code_hashes={str(x.resolve().relative_to(ROOT)):digest(x) for x in code_paths}
    code_id=sha256_json(code_hashes)
    cls=workflow_class(arms,a.acoustic_weight,code_id)
    settings=cls.load_workflow_config(config)
    require(not any(k in settings for k in ('phase7','phase9','refined_supervision')),'Use unmodified historical config')
    require(settings.get('pilot',{}).get('max_train_spans',0)>0,'Historical known-span cohort required')
    require(settings['losses']['acoustic_boundary_weight']==.02,'Historical boundary weight differs')
    require(not any(n in settings.get('experiments',{}) for n in arms),'Unexpected experiment overrides')
    manifest=dict(suite=a.suite,base_sha256=digest(config),reference=str(reference),cohort=str(cohort),neural=str(neural) if neural else None,
                  reliability_sha256=digest(mapping),device=a.device,acoustic_weight=a.acoustic_weight,code_sha256=code_id,
                  code_files=code_hashes,arms=list(arms),arm_settings={n:asdict(x) for n,x in arms.items()},pairs=[list(x) for x in pairs],development_only=True)
    print(json.dumps(manifest,indent=2),flush=True)
    if not a.execute:return
    generated=config.with_name(f'{config.stem}-phase9-{a.suite}-{code_id[:12]}-{digest(mapping)[:8]}-w{a.acoustic_weight}.toml')
    content=config.read_text()+'\n[phase9]\nsuite = '+json.dumps(a.suite)+'\ncode_sha256 = '+json.dumps(code_id)+'\n[refined_supervision]\nreliability_map = '+json.dumps(str(mapping))+'\nreliability_sha256 = '+json.dumps(digest(mapping))+'\n'
    if generated.exists():require(generated.read_text()==content,'Generated configuration collision')
    else:generated.write_text(content)
    output.mkdir(parents=True,exist_ok=a.resume)
    import fcntl
    with (output/'phase9.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        mf=output/'manifest.json'
        if mf.exists():require(json.loads(mf.read_text())==manifest,'Manifest changed; use new output')
        else:write_json(mf,manifest)
        def status(value,**extra):write_json(output/'status.json',dict(status=value,**extra))
        def run(stages):
            args=SimpleNamespace(config=str(generated),mode='pilot',output=str(output/'workflow'),device=a.device,
                reference='B2',cohort_run=str(cohort),neural_run=str(neural) if neural else None,acoustic_cache_dir=None,
                reviewed=True,synthetic=False,resume=a.resume,dry_run=False,evaluate_protected=False,stage=list(stages),
                experiment=list(arms),recipe=None,initialize_from=None,freeze_head=False,phase3a_artifact_dir=None,storage=None)
            return cls(args).run()
        try:
            status('running',stage='prepare');run(PREP)
            new=check_receipt(output/'workflow','prepare')
            for key in ('records','partitions','admission_vocabulary','admission_blank_id','articulatory_schema'):
                require(new[key]==prepared[key],f'Historical cohort mismatch: {key}')
            status('running',stage='train_and_evaluate');run(FIT)
            status('running',stage='phonetic_reporting');coverage=report(output/'workflow',output,arms,pairs)
            status('complete',**coverage,warning='Single-seed development pilot; full-only vs span comparisons differ in training schedule; shuffle controls randomize reconstruction targets only.')
        except Exception as exc:
            status('failed',error=str(exc));raise

if __name__=='__main__': main()
