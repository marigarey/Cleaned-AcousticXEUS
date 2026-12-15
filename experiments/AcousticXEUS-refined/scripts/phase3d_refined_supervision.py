#!/usr/bin/env python3
"""Plan or explicitly execute matched Phase 3D refined supervision arms."""
from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import sys
from pathlib import Path

from phase3d_weight_sweep import PREP, FIT, call, check_receipt, digest, read_json, require
from phase3d_ablations import (validate_preparation, summarize, common_boundary_report,
                              write_json, write_csv)

ARMS = ('D0','D5','D5-A','D5-C','D5-I','D6','D7','D7-R','D8','D8-R','D9','D9-R','D-shuffled')
PAIRS = (('D5-A','D5'),('D5-C','D5-A'),('D5-I','D5-A'),('D5-I','D5-C'),
         ('D5-C','D5'),('D5-I','D5'),('D7-R','D7'),('D8-R','D8'),('D9-R','D9'))


def validate_audits(reference, config, calibration, refinement):
    manifests = [read_json(p/'manifest.json') for p in (calibration, refinement)]
    for path, manifest in zip((calibration, refinement), manifests, strict=True):
        require(read_json(path/'status.json')['status']=='complete', f'Incomplete audit: {path}')
        require(manifest.get('protected') is False and manifest['config_sha256']==digest(config)
                and manifest['source_state_sha256']==digest(reference/'workflow_state.json'),
                f'Audit provenance differs: {path}')
    require(manifests[0]['cache_identity']==manifests[1]['cache_identity'], 'Audit caches differ')
    require(read_json(calibration/'status.json').get('calibration',{}).get('maps',0)>0,
            'Calibration results absent')
    return calibration/'reliability_maps.csv', refinement/'selected_configs.json'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('base-config','reference-run','calibration-run','refinement-run','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--execute',action='store_true',help='Explicitly authorize real training; default is read-only plan')
    args=p.parse_args(); repo=Path.cwd().resolve(); sys.path.insert(0,str(repo))
    from src.phase3d.workflow import Workflow
    from src.phase3d.experiments import select, MATRIX
    from src.phase3d.reliability import VARIANTS, load_supervision
    from src.phase3d.boundary import BoundaryTeacherConfig
    from src.phase3c.acoustic import Config, feature_groups
    config,reference,calibration,refinement,output=(getattr(args,k).resolve() for k in
        ('base_config','reference_run','calibration_run','refinement_run','output'))
    require(repo in config.parents,'Use the historical config copied into this separate worktree')
    pre=check_receipt(reference,'preflight')
    require(not pre['synthetic'] and not pre['protected_evaluation_enabled'] and pre['device']==args.device
            and pre['config_sha256']==digest(config),'Use exact historical real-pilot config and device')
    prepared=check_receipt(reference,'prepare'); extracted=check_receipt(reference,'extract')
    cohort=Path(prepared['source_run']).resolve(); neural=Path(extracted['neural_cache_reused']).resolve()
    for source in (reference,calibration,refinement,cohort,neural,repo):
        require(output!=source and source not in output.parents and output not in source.parents,'Output overlaps input or worktree')
    mapping,boundary=validate_audits(reference,config,calibration,refinement)
    settings=Workflow.load_workflow_config(config); losses=settings['losses']
    require(all(losses.get(k)==v for k,v in dict(acoustic_weight=.02,boundary_weight=.05,
        acoustic_boundary_weight=.02,articulatory_weight=.1).items()),'Historical weights differ')
    require('refined_supervision' not in settings,'Base config already has refined settings')
    specs=select(ARMS,settings.get('experiments',{}))
    for name in ARMS:
        control=VARIANTS.get(name,(name,))[0]
        require(specs[name]==MATRIX[control],f'Unexpected experiment override: {name}')
        opt={**settings['training'],**settings.get('pilot',{}),**settings.get('selection',{}),
             **settings.get('optimization',{}).get('strategies',{}).get('replacement',{}),
             **settings.get('optimization',{}).get('experiments',{}).get(control,{})}
        require(opt.get('gradient_diagnostics') is True and opt.get('gradient_diagnostics_interval')==5
                and opt.get('gradient_diagnostics_max_batches')==16,f'Diagnostic settings differ: {name}')
    artifact=dict(reliability_map=str(mapping),reliability_sha256=digest(mapping),
                  boundary_config=str(boundary),boundary_sha256=digest(boundary))
    load_supervision(artifact,ARMS,feature_groups(Config(**settings.get('acoustic',{}))),
                     BoundaryTeacherConfig(**settings.get('boundary_teacher',{})))
    manifest=dict(models=list(ARMS),pairs=PAIRS,variants=VARIANTS,base_config_sha256=digest(config),
        reference=str(reference),cohort=str(cohort),neural=str(neural),device=args.device,losses=losses,
        artifacts=artifact,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_state_sha256=digest(reference/'workflow_state.json'),protected=False)
    if not args.execute:
        print(json.dumps(manifest,indent=2)); return
    # Generated config lives beside the base so inherited relative paths remain valid.
    generated=config.with_name(config.stem+'-refined-'+digest(mapping)[:8]+'-'+digest(boundary)[:8]+'.toml')
    content=config.read_text()+'\n[refined_supervision]\n'+''.join(f'{k} = {json.dumps(v)}\n' for k,v in artifact.items())
    if generated.exists(): require(generated.read_text()==content,'Generated config collision')
    else:
        with generated.open('x') as f: f.write(content)
    output.mkdir(parents=True,exist_ok=False)
    manifest['generated_config']=str(generated); manifest['generated_config_sha256']=digest(generated)
    write_json(output/'manifest.json',manifest)
    with (output/'refined.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run=output/'workflow'
        cmd=[sys.executable,'-m','src.phase3d.workflow','--config',generated,'--mode','pilot','--device',args.device,
             '--reference','B3','--cohort-run',cohort,'--neural-run',neural,'--output',run,'--reviewed',
             *[x for name in ARMS for x in ('--experiment',name)]]
        try:
            write_json(output/'status.json',{'status':'running','stage':'prepare'})
            call(cmd+[x for stage in PREP for x in ('--stage',stage)],repo)
            validate_preparation(run,reference,ARMS)
            write_json(output/'status.json',{'status':'running','stage':'train_and_evaluate'})
            call(cmd+[x for stage in FIT for x in ('--stage',stage)],repo)
            validate_preparation(run,reference,ARMS)
            rows,gradients,details,comparisons=summarize(run,reference,ARMS,specs,losses)
            # Compare full initial tensors for each matched pair, not only fusion/IPA.
            import torch
            for candidate,control in PAIRS:
                a=torch.load(run/candidate/'checkpoints/initial.pt',map_location='cpu',weights_only=False)['model']
                b=torch.load(run/control/'checkpoints/initial.pt',map_location='cpu',weights_only=False)['model']
                require(a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a),f'Initial tensors differ: {candidate}/{control}')
            from src.phase3d.evaluation import paired
            evaluation=check_receipt(run,'evaluate')
            for decoder in ('greedy','calibrated'):
                greedy=evaluation['primary_greedy_results']; calibrated=evaluation['decoder_calibrated_results']
                results=greedy if decoder=='greedy' else {**greedy,**calibrated}
                for candidate,control in PAIRS:
                    effect=paired(results[candidate]['rows'],results[control]['rows'],repetitions=2000,seed=3301)
                    for metric,value in effect.items():
                        comparisons.append(dict(decoder=decoder,candidate=candidate,control=control,metric=metric,effect=value))
            write_csv(output/'refined_summary.csv',rows); write_csv(output/'gradient_summary.csv',gradients)
            write_json(output/'paired_comparisons.json',comparisons); write_json(output/'auxiliary_metrics.json',details)
            write_json(output/'verified_boundary_metrics.json',common_boundary_report(run,generated,args.device,ARMS,specs))
            write_json(output/'status.json',{'status':'complete','development_only':True,'warning':'Single-seed exploratory pilot'})
        except Exception as exc:
            write_json(output/'status.json',{'status':'failed','error':str(exc)}); raise


if __name__=='__main__': main()
