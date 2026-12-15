#!/usr/bin/env python3
"""Development-only unified representation/acoustic supervision experiment."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from phase3d_weight_sweep import PREP, FIT, check_receipt, digest, require

ARMS = ('U0', 'U1', 'U2', 'U3', 'U4', 'U5', 'U6', 'U4-S', 'U5-S', 'U6-A')
PAIRS = (('U1','U0'), ('U2','U1'), ('U3','U2'), ('U4','U2'),
         ('U5','U3'), ('U5','U4'), ('U5','U2'), ('U6','U5'),
         ('U4','U4-S'), ('U5','U5-S'), ('U6','U6-A'), ('U6-A','U5'))


def register():
    from src.phase3d.experiments import MATRIX, Experiment, ALL
    from src.phase3d.reliability import VARIANTS
    entries = {
        'U0': Experiment(), 'U1': Experiment(), 'U2': Experiment(),
        'U3': Experiment(boundary_supervision='acoustic'),
        'U4': Experiment(ALL),
        'U5': Experiment(ALL, boundary_supervision='acoustic'),
        'U7': Experiment(ALL, boundary_supervision='acoustic'),
        'U4-S': Experiment(ALL, shuffle=True),
        'U5-S': Experiment(ALL, boundary_supervision='acoustic', shuffle=True),
    }
    variants = {'U6': ('U5','feature_isotonic','original'),
                'U6-A': ('U5','raw_absolute','original')}
    for target, items in ((MATRIX, entries), (VARIANTS, variants)):
        for name, value in items.items():
            require(name not in target or target[name] == value, f'Experiment collision: {name}')
            target[name] = value


def architecture(name, base):
    # Do not consume final-layer logits: the residual B3 head would defeat truncation.
    return replace(base, experiment_id=name,
                   representations=('12',) if name == 'U0' else ('frontend','12'),
                   fusion_method='concat' if name == 'U0' else 'gated',
                   known_span_training=name not in ('U0','U1'),
                   head_strategy='replacement', articulatory=False)


def workflow_class():
    register()
    from src.phase3d.workflow import Workflow
    from src.phase3b.experiments import EXPERIMENTS
    from src.artifacts import sha256_json

    class UnifiedWorkflow(Workflow):
        def __init__(self, args):
            super().__init__(args)
            self.selected = {name: replace(architecture(name, EXPERIMENTS['B2']),
                                           boundary=spec.boundary)
                             for name, spec in self.selected.items()}
            self.code_sha256 = sha256_json([self.code_sha256, digest(Path(__file__))])
            self.acoustic_identity['implementation'] = self.code_sha256
            self.external_identity.append(['phase7', {n:s.to_dict() for n,s in self.selected.items()},
                                           self.config['phase7']])

        def _optimization_settings(self, spec):
            result = super()._optimization_settings(spec)
            result['acoustic_weight'] = (self.config['phase7']['acoustic_weight']
                                         if self.matrix[spec.experiment_id]['groups'] else 0.0)
            if spec.experiment_id == 'U7':
                result['adaptive_loss_weighting'] = True
            result['gradient_diagnostics'] = True
            result['gradient_diagnostics_interval'] = 5
            result['gradient_diagnostics_max_batches'] = 16
            return result

    return UnifiedWorkflow


def validate_source(reference, config, calibration, device):
    pre = check_receipt(reference, 'preflight')
    require(not pre['synthetic'] and not pre['protected_evaluation_enabled'], 'Real nonprotected pilot required')
    require(pre['config_sha256'] == digest(config) and pre['device'] == device,
            'Use the exact historical config and device')
    prepared = check_receipt(reference, 'prepare')
    extracted = check_receipt(reference, 'extract')
    manifest = json.loads((calibration/'manifest.json').read_text())
    status = json.loads((calibration/'status.json').read_text())
    require(status['status'] == 'complete' and status.get('calibration',{}).get('maps',0)>0,
            'Incomplete reliability calibration')
    require(manifest.get('protected') is False and manifest['config_sha256'] == digest(config)
            and manifest['source_state_sha256'] == digest(reference/'workflow_state.json'),
            'Reliability calibration provenance differs')
    mapping = calibration/'reliability_maps.csv'
    require(mapping.is_file(), 'Missing reliability map')
    return prepared, extracted, mapping


def report(run, output):
    from src.phase3d.evaluation import paired
    from src.evaluation.required_metrics import ensure_phonetic_metrics
    import torch
    evaluation = check_receipt(run,'evaluate')
    require(evaluation['partition']=='development' and not evaluation['protected_evaluation_explicitly_enabled'],
            'Expected development-only evaluation')
    training = check_receipt(run,'train')['experiments']
    readiness = check_receipt(run,'readiness')['experiments']
    calibration = check_receipt(run,'calibrate')['experiments']
    # Shared initialization is meaningful for U1 onward, not across fusion architectures.
    initial = {n:torch.load(run/n/'checkpoints/initial.pt', map_location='cpu', weights_only=False)['model'] for n in ARMS}
    adaptive = 'U7' in ARMS
    baseline = 'U5' if adaptive else 'U1'
    keys = list(initial[baseline]) if adaptive else [k for k in initial[baseline] if k.startswith(('fusion.','ipa_head.'))]
    compared = ARMS if adaptive else ARMS[1:]
    require(keys and all(set(keys).issubset(initial[n]) and torch.equal(initial[baseline][k], initial[n][k]) for n in compared for k in keys),
            'Shared initialization differs')
    control = 'U5' if adaptive else 'U2'
    for n in (ARMS if adaptive else ARMS[2:]):
        for field in ('planned_optimizer_updates','batches_per_epoch','first_epoch_draws_by_cohort','training'):
            require(readiness[n][field]==readiness[control][field],f'Span training plan mismatch: {n}/{field}')
        require(training[n]['optimizer_steps']==training[control]['optimizer_steps'],f'Actual update mismatch: {n}')
    rows, effects = [], []
    for decoder in ('greedy','calibrated'):
        results = dict(evaluation['primary_greedy_results'])
        if decoder=='calibrated':
            for n in ARMS:
                if n in evaluation['decoder_calibrated_results']:
                    results[n]=evaluation['decoder_calibrated_results'][n]
                else:
                    d=calibration[n]['selected']
                    require(d['decoder']=='greedy' and d['blank_bias']==0 and d['temperature']==1,
                            f'Missing calibrated result: {n}')
        results = {
            n: ensure_phonetic_metrics(results[n])
            for n in ARMS
        }
        for n in ARMS:
            m=results[n]['summary']['micro']
            rows.append(dict(model=n,decoder=decoder,per=m.get('per'),pfer=m['pfer'],fed=m['fed'],
                             feature_coverage=results[n]['summary']['feature_metric_utterances'] / len(results[n]['rows']),
                             deletion_rate=m.get('deletion_rate'),insertion_rate=m.get('insertion_rate'),
                             substitution_rate=m.get('substitution_rate'),updates=training[n]['optimizer_steps'],
                             parameters=training[n]['trainable_parameters'],best_epoch=training[n]['best_epoch']))
        for candidate,control in PAIRS:
            effects.append(dict(decoder=decoder,candidate=candidate,control=control,
                                effects=paired(results[candidate]['rows'],results[control]['rows'],repetitions=2000,seed=3301)))
    with (output/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (output/'paired.json').write_text(json.dumps(effects,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else x.item()))


def main():
    global ARMS, PAIRS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--adaptive-only', action='store_true', help='Matched U5 versus U7 experiment')
    for key in ('base-config','reference-run','calibration-run','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--acoustic-weight',type=float,default=.5,choices=(.02,.1,.5,1.0))
    p.add_argument('--reuse-neural',action='store_true',help='Only if verified cache contains every admitted span')
    p.add_argument('--execute',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.adaptive_only:
        ARMS, PAIRS = ('U5','U7'), (('U7','U5'),)
    config,reference,calibration,output=(getattr(a,k).resolve() for k in ('base_config','reference_run','calibration_run','output'))
    require(ROOT in config.parents,'Copy historical config into this worktree, keeping relative paths intact')
    prepared, extracted, mapping=validate_source(reference,config,calibration,a.device)
    cohort=Path(prepared['source_run']).resolve()
    neural=Path(extracted['neural_cache_reused']).resolve() if a.reuse_neural else None
    for source in (ROOT,reference,calibration,cohort,*([neural] if neural else [])):
        require(output!=source and source not in output.parents and output not in source.parents,'Output overlaps input/worktree')
    cls=workflow_class()
    settings=cls.load_workflow_config(config)
    require('refined_supervision' not in settings and 'phase7' not in settings,'Use unmodified diagnostic base config')
    require(settings.get('pilot',{}).get('max_train_spans',0)>0,'Pilot config must admit known spans')
    require(settings['losses']['acoustic_boundary_weight']==.02,'Expected historical D7 boundary weight')
    require(not any(n in settings.get('experiments',{}) for n in ARMS),'Unexpected U-arm overrides')
    manifest=dict(base_sha256=digest(config),reference=str(reference),cohort=str(cohort),neural=str(neural) if neural else None,
                  reliability_sha256=digest(mapping),device=a.device,acoustic_weight=a.acoustic_weight,
                  code_sha256=digest(Path(__file__)),arms=ARMS,development_only=True)
    print(json.dumps(manifest,indent=2),flush=True)
    if not a.execute: return
    generated=config.with_name(config.stem+'-phase7-'+digest(mapping)[:8]+'-w'+str(a.acoustic_weight)+'.toml')
    content=config.read_text()+'\n[phase7]\nacoustic_weight = '+str(a.acoustic_weight)+'\n[refined_supervision]\nreliability_map = '+json.dumps(str(mapping))+'\nreliability_sha256 = '+json.dumps(digest(mapping))+'\n'
    if generated.exists(): require(generated.read_text()==content,'Generated config collision')
    else: generated.write_text(content)
    output.mkdir(parents=True,exist_ok=a.resume)
    mf=output/'manifest.json'
    if mf.exists(): require(json.loads(mf.read_text())==json.loads(json.dumps(manifest)),'Manifest changed')
    else: mf.write_text(json.dumps(manifest,indent=2))
    import fcntl
    with (output/'phase7.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def status(value,**extra):
            (output/'status.json').write_text(json.dumps(dict(status=value,**extra),indent=2))
        def run(stages):
            args=SimpleNamespace(config=str(generated), mode='pilot', output=str(output/'workflow'), device=a.device,
                reference='B2', cohort_run=str(cohort), neural_run=str(neural) if neural else None,
                acoustic_cache_dir=None, reviewed=True, synthetic=False,resume=a.resume,dry_run=False,
                evaluate_protected=False,stage=list(stages),experiment=list(ARMS),recipe=None,
                initialize_from=None,freeze_head=False,phase3a_artifact_dir=None,storage=None)
            return cls(args).run()
        try:
            status('running',stage='prepare')
            run(PREP)
            new=check_receipt(output/'workflow','prepare')
            for key in ('records','partitions','admission_vocabulary','admission_blank_id','articulatory_schema'):
                require(new[key]==prepared[key],f'Historical cohort mismatch: {key}')
            status('running',stage='train_and_evaluate')
            run(FIT)
            report(output/'workflow',output)
            status('complete',warning='Single-seed exploratory pilot; span arms may use more updates than U0/U1')
        except Exception as exc:
            status('failed',error=str(exc)); raise


if __name__=='__main__': main()
