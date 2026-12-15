#!/usr/bin/env python3
"""Read-only development follow-up: paired phonetic and fixed-decoder analyses."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def index(rows):
    result = {r['utt_id']: r for r in rows}
    require(len(result) == len(rows) and bool(result), 'Empty or duplicate utterances')
    return result


def matched(left, right):
    a, b = index(left), index(right)
    require(a.keys() == b.keys(), 'Utterance membership differs')
    for uid in a:
        for field in ('reference_tokens', 'reference_phone_count', 'recording_cluster', 'language', 'cohort'):
            require(a[uid][field] == b[uid][field], f'{uid}: mismatched {field}')
        require(bool(a[uid]['recording_cluster']), f'{uid}: missing cluster')
    return [(a[uid], b[uid]) for uid in sorted(a)]


def bootstrap(left, right, metric, repetitions, seed):
    pairs = matched(left, right)
    field = {'per': 'errors', 'pfer': 'fed'}[metric]
    groups = defaultdict(lambda: np.zeros(3, dtype=float))
    for a, b in pairs:
        if a[field] is None or b[field] is None:
            continue
        groups[a['recording_cluster']] += (a[field], b[field], a['reference_phone_count'])
    matrix = np.asarray([groups[k] for k in sorted(groups)])
    n = len(matrix)
    if not n or not matrix[:, 2].sum():
        return dict(metric=metric, clusters=n, difference=None, ci95_low=None, ci95_high=None)
    total = matrix.sum(axis=0)
    effect = 100 * (total[0] - total[1]) / total[2]
    bounds = [None, None]
    valid = 0
    if n >= 2:
        rng = np.random.default_rng(seed)
        draws = matrix[rng.integers(n, size=(repetitions, n))].sum(axis=1)
        draws = draws[draws[:, 2] > 0]
        valid = len(draws)
        if valid:
            bounds = np.quantile(100 * (draws[:, 0] - draws[:, 1]) / draws[:, 2], [.025, .975]).tolist()
    return dict(metric=metric, clusters=n, reference_phones=int(total[2]),
                matched_utterances=sum(a[field] is not None and b[field] is not None for a,b in pairs),
                candidate=100*total[0]/total[2], control=100*total[1]/total[2],
                difference=effect, ci95_low=bounds[0], ci95_high=bounds[1],
                valid_bootstrap_draws=valid)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def write_csv(path, rows):
    require(bool(rows), f'No rows for {path}')
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def score_rows(rows):
    from src.evaluation.metrics import token_metrics
    result = []
    for r in rows:
        m = token_metrics(r['reference_tokens'], r['hypothesis_tokens'], features=True)
        for k in ('reference_phone_count', 'errors', 'substitutions', 'insertions', 'deletions'):
            require(m[k] == r[k], f"Historical score mismatch: {r['utt_id']}/{k}")
        result.append({**r, **m})
    return result


def saved_rows(abl, recovery):
    manifest = read(abl/'ablation_manifest.json')
    status = read(abl/'status.json')
    ev = read(abl/'workflow/evaluate.json')
    cal = read(abl/'workflow/calibrate.json')
    require(status['status'] == 'complete' and status['development_only'], 'Incomplete or nondevelopment ablation')
    require(ev['partition'] == 'development' and not ev['protected_evaluation_explicitly_enabled'], 'Protected evaluation refused')
    require(cal['partition'] == 'calibration', 'Wrong calibration partition')
    names = manifest['models']
    groups = defaultdict(list)
    if recovery:
        rs = read(recovery/'status.json')
        require(rs['status'] == 'complete' and rs['development_only'], 'Incomplete recovery')
        require(Path(rs['source']).resolve() == abl.resolve(), 'Recovery source mismatch')
        with (recovery/'scored_rows.jsonl').open() as f:
            for line in f:
                r = json.loads(line); groups[r['model'], r['decoder']].append(r)
        require(set(groups) == {(n,d) for n in names for d in ('greedy','calibrated')}, 'Recovery arms mismatch')
    for n in names:
        greedy = ev['primary_greedy_results'][n]
        selected = cal['experiments'][n]['selected']
        calibrated = ev['decoder_calibrated_results'].get(n)
        if calibrated is None:
            require(selected['decoder']=='greedy' and selected['blank_bias']==0 and selected['temperature']==1, 'Missing calibrated rows')
            calibrated = greedy
        for d, result in [('greedy',greedy),('calibrated',calibrated)]:
            key = n,d
            if recovery:
                for a,b in matched(groups[key],result['rows']):
                    for f in ('hypothesis_tokens','errors','substitutions','insertions','deletions'):
                        require(a[f]==b[f], f'Recovery mismatch: {key}/{f}')
            else:
                groups[key] = score_rows(result['rows'])
    return names, dict(groups), cal


def fixed_decoder(abl, config, names, calibration, groups):
    from src.phase3d.post_training import PostTrainingWorkflow, _historical_receipts
    import torch
    from src.phase3b.data import collate_sequences, forward_batch
    from src.phase3b.evaluation import _to_device
    from src.phase3.calibration import Calibration, calibrate_logits
    from src.phase3.decoding import greedy_decode, prefix_beam_decode
    from src.evaluation.metrics import token_metrics
    root = (abl/'workflow').resolve()
    _historical_receipts(root)
    wf = PostTrainingWorkflow(SimpleNamespace(config=str(config), mode='pilot', device='cpu', neural_run=None, phase3a_artifact_dir=None), root)
    codec = wf._codec()
    selected = calibration['experiments']['D0']['selected']
    for n in names:
        # Reuse predictions only when the complete decoding policy is identical.
        own = calibration['experiments'][n]['selected']
        fields = ('decoder','beam_width','blank_bias','temperature')
        if all(own.get(k)==selected.get(k) for k in fields):
            rows = groups[n,'calibrated']
            origin = 'historical_calibrated'
        elif selected['decoder']=='greedy' and selected['blank_bias']==0 and selected['temperature']==1:
            rows = groups[n,'greedy']; origin = 'historical_greedy'
        else:
            model = wf._load_model(n)
            # Phase3DModel.forward consumes neural representations only.
            # Base dataset avoids training-only acoustic sidecars and target masks.
            dataset = wf._dataset('development')
            model.to('cpu').eval()
            historical = index(groups[n,'greedy'])
            rows = []
            with torch.inference_mode():
                for item in dataset:
                    batch = _to_device(collate_sequences([item], inference=True), 'cpu')
                    valid = batch['mask'][0]
                    logits = (forward_batch(model,batch)['ipa_logits'][0][valid].cpu().numpy()
                              if valid.any() else np.empty((0,len(codec['vocabulary'])),dtype=np.float32))
                    logits = calibrate_logits(logits,codec['blank_id'],Calibration(blank_bias=selected['blank_bias'],temperature=selected['temperature']))
                    decode = prefix_beam_decode if selected['decoder']=='beam' else greedy_decode
                    options = {'beam_width':selected['beam_width']} if selected['decoder']=='beam' else {}
                    prediction = decode(logits,codec['vocabulary'],codec['blank_id'],**options)
                    record = batch['records'][0]
                    original = historical[record['utt_id']]
                    require(record['reference']==original['reference_tokens'], 'Checkpoint inference reference mismatch')
                    metrics = token_metrics(original['reference_tokens'],list(prediction.tokens),features=True)
                    rows.append({**original,**metrics,'empty_prediction':not prediction.tokens})
            origin = 'cpu_checkpoint_inference'
            del model, dataset
        matched(rows, groups[n,'greedy'])
        groups[n,'shared_d0'] = rows
        print(f'Shared decoder {n}: {origin}', flush=True)
        yield dict(model=n, origin=origin, **selected)


def reports(groups, names, output, repetitions, seed):
    from src.evaluation.metrics import aggregate
    from src.evaluation.alignment import align_phones
    from src.evaluation.articulatory_errors import articulatory_confusions
    overall, languages, articulation, pairs, interactions = [], [], {}, [], []
    decoders = sorted({d for _,d in groups})
    for d in decoders:
        baseline = groups['D0',d]
        common = set(index(baseline))
        for n in names:
            rows = groups[n,d]; matched(rows, baseline)
            common &= {r['utt_id'] for r in rows if r['fed'] is not None}
        for n in names:
            rows = groups[n,d]
            a = aggregate(rows)
            overall.append(dict(model=n, decoder=d, utterances=len(rows), feature_utterances=a['feature_metric_utterances'], reference_phones=a['reference_phones'], common_feature_utterances=len(common), **a['micro']))
            by_lang = defaultdict(list); substitutions=[]
            for r in rows:
                by_lang[r['language']].append(r)
                substitutions.extend((s.reference_phone,s.predicted_phone) for s in align_phones(r['reference_tokens'],r['hypothesis_tokens']) if s.operation=='substitution')
            for lang, subset in sorted(by_lang.items()):
                a=aggregate(subset)
                languages.append(dict(model=n,decoder=d,language=lang,utterances=len(subset),clusters=len({r['recording_cluster'] for r in subset}),reference_phones=a['reference_phones'],feature_utterances=a['feature_metric_utterances'],**a['micro']))
            conf=articulatory_confusions(substitutions)
            articulation[f'{n}__{d}']={'total_substitutions':len(substitutions),**conf}
        comparisons=[(n,'D0') for n in names if n!='D0']
        comparisons += [(a,b) for a,b in [('D5','D-shuffled'),('D5','D-pm'),('D8','D6'),('D8','D7'),('D9','D5')] if a in names and b in names]
        for n,c in comparisons:
            left,right=groups[n,d],groups[c,d]
            for metric in ('per','pfer'):
                if metric=='pfer':
                    if not common: continue
                    a=[r for r in left if r['utt_id'] in common]; b=[r for r in right if r['utt_id'] in common]
                else: a,b=left,right
                pairs.append({**bootstrap(a,b,metric,repetitions,seed), 'candidate': n, 'control': c, 'decoder': d})
    if 'shared_d0' in decoders:
        for n in names:
            for metric in ('per','pfer'):
                interactions.append(dict(model=n,comparison='own_calibrated_minus_shared_D0',**bootstrap(groups[n,'calibrated'],groups[n,'shared_d0'],metric,repetitions,seed)))
    write_csv(output/'overall.csv',overall); write_csv(output/'per_language.csv',languages)
    write_csv(output/'paired_bootstrap.csv',pairs); write_json(output/'articulatory_confusions.json',articulation)
    if interactions: write_csv(output/'decoder_interactions.csv',interactions)
    with (output/'scored_rows.jsonl').open('w') as f:
        for (n,d),rows in groups.items():
            for row in rows: f.write(json.dumps({**row,'model':n,'decoder':d},ensure_ascii=False,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ablation',type=Path,required=True); p.add_argument('--recovery',type=Path)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--config',type=Path)
    p.add_argument('--shared-decoder',action='store_true'); p.add_argument('--repetitions',type=int,default=10000); p.add_argument('--seed',type=int,default=3301)
    args=p.parse_args(); abl=args.ablation.resolve(); output=args.output.resolve()
    require(args.repetitions>0,'Positive bootstrap repetitions required')
    require(not args.shared_decoder or args.config is not None,'Shared decoder requires original --config')
    for source in [abl]+([args.recovery.resolve()] if args.recovery else []):
        require(output!=source and source not in output.parents and output not in source.parents,'Output overlaps source')
    require(not output.exists(),'Use a new output directory')
    names,groups,cal=saved_rows(abl,args.recovery)
    output.mkdir(parents=True)
    write_json(output/'status.json',{'status':'running'})
    try:
        policies=list(fixed_decoder(abl,args.config,names,cal,groups)) if args.shared_decoder else []
        write_json(output/'decoder_policy.json',{'shared':policies,'original':{n:cal['experiments'][n]['selected'] for n in names}})
        reports(groups,names,output,args.repetitions,args.seed)
        write_json(output/'status.json',{'status':'complete','models':len(names),'evaluations':len(groups),'development_only':True,'retrained':False,'shared_decoder':args.shared_decoder,'bootstrap_repetitions':args.repetitions,'seed':args.seed,'source':str(abl),'evaluate_sha256':sha256(abl/'workflow/evaluate.json'),'warning':'Exploratory single-seed results; nominal unadjusted cluster-bootstrap intervals, not training-seed uncertainty. FED is redundant with PFER on matched cohorts.'})
    except Exception as e:
        write_json(output/'status.json',{'status':'failed','error':str(e)}); raise
    print(f'Completed: {output}',flush=True)


if __name__=='__main__': main()
