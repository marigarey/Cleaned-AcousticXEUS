#!/usr/bin/env python3
"""Read-only comparative inference on completed, isolated WAV files."""
import argparse
import csv
import hashlib
import html
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.phoneticxeus import PhoneticXEUSRecognizer
from src.phase3b.model import Phase3BModel
from src.phase3.calibration import Calibration, calibrate_logits
from src.phase3.decoding import greedy_decode, prefix_beam_decode
from src.evaluation.alignment import align_phones
from src.evaluation.metrics import token_metrics
from src.representations.alignment import align_to_grid


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def load_head(run, name, device):
    root = run / 'workflow' if (run / 'workflow').is_dir() else run
    codec = read(root / 'extract.json')['codec']
    selected = read(root / 'select.json')['experiments'][name]
    assert selected['status'] == 'trained'
    checkpoint = Path(selected['checkpoint'])
    if not checkpoint.is_file():
        checkpoint = root / name / 'checkpoints/best.pt'
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = payload['model']
    layers = ('frontend', '12') if name == 'U5' else ('12',)
    width = state['ipa_head.weight'].shape[1]
    temporal = state.get('fusion.temporal.0.weight')
    model = Phase3BModel({k: codec['dimensions'][k] for k in layers}, width,
                         len(codec['vocabulary']), fusion_method='gated' if name == 'U5' else 'concat',
                         boundary='boundary_head.weight' in state,
                         temporal_kernel_size=temporal.shape[-1] if temporal is not None else None)
    # Only reconstruction heads are training-only; reject every other mismatch.
    model.load_state_dict({k:v for k,v in state.items() if not k.startswith('acoustic_heads.')}, strict=True)
    dec = read(root / 'calibrate.json')['experiments'][name]['selected']
    return model.to(device).eval(), codec, dec, sha(checkpoint)


def decode(logits, vocab, blank, settings):
    logits = calibrate_logits(logits, blank, Calibration(blank_bias=float(settings['blank_bias']), temperature=float(settings['temperature'])))
    mode = settings['decoder']
    if mode == 'greedy':
        return greedy_decode(logits, vocab, blank)
    if mode in ('beam', 'prefix_beam', 'prefix-beam', 'ctc_prefix_beam'):
        return prefix_beam_decode(logits, vocab, blank, beam_width=int(settings['beam_width']))
    raise ValueError(f'Unknown decoder: {settings}')


def audio(path):
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Empty or nonfinite audio')
    duration = len(x)/sr
    if sr != 16000:
        g = math.gcd(sr, 16000)
        x = resample_poly(x, 16000//g, sr//g).astype(np.float32)
    return x, sr, duration


def comparison(left, right):
    a,b = left['tokens'],right['tokens']
    metrics = token_metrics(a,b,features=True)
    denominator = max(len(a),len(b))
    return {'edits':metrics['errors'], 'disagreement_pct':100*metrics['errors']/denominator if denominator else 0.,
            'feature_edit_distance':metrics['fed'], 'feature_distance_per_max_phone':metrics['fed']/denominator if denominator and metrics['fed'] is not None else None,
            'unsupported_ipa':metrics['unsupported_ipa'], 'alignment':[s.to_dict() for s in align_phones(a,b)]}


def anchor_alignment(anchor, others):
    # Original-anchored multiple alignment; insertion slots align by order only.
    slots = {name: {} for name in others}
    for name, tokens in others.items():
        pos = 0
        for step in align_phones(anchor, tokens):
            if step.reference_index is None:
                slots[name].setdefault((pos, 'insert'), []).append(step.predicted_phone)
            else:
                pos = step.reference_index
                slots[name][(pos,'phone')] = step.predicted_phone
                pos += 1
    columns=[]
    for i in range(len(anchor)+1):
        inserted=[slots[n].get((i,'insert'),[]) for n in others]
        for j in range(max(map(len,inserted),default=0)):
            columns.append({'original':None, **{n:seq[j] if j<len(seq) else None for n,seq in zip(others,inserted)}})
        if i<len(anchor):
            columns.append({'original':anchor[i],**{n:slots[n].get((i,'phone')) for n in others}})
    return columns


def csvout(path, rows, fields):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def summarize(out, records):
    import panphon
    ft=panphon.FeatureTable()
    phones=Counter(); bigrams=Counter(); features=Counter(); unsupported=Counter()
    pairs=[]; agreements=[]; disagreements=[]
    for rec in records:
        models=rec['models']; source=rec['source']
        for name,m in models.items():
            ts=m['tokens'];phones.update((name,t) for t in ts);bigrams.update((name,a,b) for a,b in zip(ts,ts[1:]))
            for t in ts:
                if ft.ipa_segs(t)!=[t]: unsupported[name,t]+=1;continue
                for feature,value in zip(ft.names,ft.word_to_vector_list(t,numeric=True)[0]): features[name,feature,int(value)]+=1
        for a,b in itertools.combinations(models,2):
            m=comparison(models[a],models[b]); rec.setdefault('pairwise_alignments',{})[f'{a}__{b}']=m.pop('alignment')
            m['unsupported_ipa']=json.dumps(m['unsupported_ipa'],ensure_ascii=False)
            pairs.append({'source':source,'model_a':a,'model_b':b,**m})
        columns=anchor_alignment(models['original']['tokens'],{n:m['tokens'] for n,m in models.items() if n!='original'})
        same=sum(len(set(c.values()))==1 for c in columns)
        agreements.append({'source':source,'aligned_columns':len(columns),'all_agree':same,'agreement_pct':100*same/len(columns) if columns else None})
        disagreements.extend({'source':source,'column':i,**c} for i,c in enumerate(columns) if len(set(c.values()))!=1)
        rec['aligned_columns']=columns
    csvout(out/'pairwise_distances.csv',pairs,['source','model_a','model_b','edits','disagreement_pct','feature_edit_distance','feature_distance_per_max_phone','unsupported_ipa'])
    csvout(out/'model_agreement.csv',agreements,['source','aligned_columns','all_agree','agreement_pct'])
    csvout(out/'disagreements.csv',disagreements,['source','column','original','B2','U5'])
    csvout(out/'phone_frequencies.csv',[{'model':m,'phone':p,'count':c} for (m,p),c in phones.most_common()],['model','phone','count'])
    inventory=sorted({p for _,p in phones})
    csvout(out/'phone_inventory.csv',[{'phone':p,**{m:phones[m,p] for m in ('original','B2','U5')}} for p in inventory],['phone','original','B2','U5'])
    csvout(out/'phone_bigrams.csv',[{'model':m,'first':a,'second':b,'count':c} for (m,a,b),c in bigrams.most_common()],['model','first','second','count'])
    csvout(out/'articulatory_features.csv',[{'model':m,'feature':f,'value':v,'count':c} for (m,f,v),c in sorted(features.items())],['model','feature','value','count'])
    csvout(out/'unsupported_ipa.csv',[{'model':m,'phone':p,'count':c} for (m,p),c in unsupported.items()],['model','phone','count'])
    for name in ('original','B2','U5'):
        with (out/f'{name}.jsonl').open('w') as f:
            for rec in records: f.write(json.dumps({'source':rec['source'],**rec['models'][name]},ensure_ascii=False)+'\n')
    write(out/'comparisons.json',records)
    sections=['<!doctype html><meta charset=utf-8><title>Shared encoder comparisons</title>',
              '<style>body{font:16px system-ui;max-width:1100px;margin:30px auto;padding:16px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:5px}.diff{background:#ffebc2}section{margin-bottom:32px;overflow:auto}</style>',
              '<h1>Shared encoder comparisons</h1><p>Model agreement is not accuracy. Alignment is Original-anchored; insertion ordering is heuristic.</p>']
    for rec in records:
        sections.append('<section><h2>'+html.escape(rec['source'])+'</h2>')
        for n,m in rec['models'].items():
            sections.append('<p><b>'+html.escape(n)+'</b>: '+html.escape(' '.join(m['tokens']))+'</p>')
        sections.append('<table>')
        for n in ('original','B2','U5'):
            sections.append('<tr><th>'+n+'</th>'+''.join('<td'+(' class="diff"' if len(set(c.values()))!=1 else '')+'>'+html.escape(c[n] or '—')+'</td>' for c in rec['aligned_columns'])+'</tr>')
        sections.append('</table></section>')
    (out/'comparison.html').write_text('\n'.join(sections),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True,help='Directory containing ONLY completed isolated WAVs')
    p.add_argument('--phase7-run',type=Path,required=True)
    p.add_argument('--b2-run',type=Path,help='Historical B2 run; default uses matched Phase7 U0 B2 architecture')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--cache-dir',type=Path)
    p.add_argument('--max-seconds',type=float,default=30,help='Reject longer clips; no silent truncation')
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    if a.max_seconds<=0 or (a.limit is not None and a.limit<1): p.error('Limits must be positive')
    inp=a.input.resolve(); out=a.output.resolve()
    if not inp.is_dir() or inp==out or inp in out.parents or out in inp.parents: p.error('Use separate input and output directories')
    out.mkdir(parents=True,exist_ok=True); (out/'items').mkdir(exist_ok=True)
    import fcntl
    lock=(out/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if read(a.phase7_run/'status.json')['status']!='complete': raise ValueError('Phase 7 is not complete')
    heads={'B2':load_head(a.b2_run or a.phase7_run,'B2' if a.b2_run else 'U0',a.device),'U5':load_head(a.phase7_run,'U5',a.device)}
    rec=PhoneticXEUSRecognizer.load(device=a.device,local_files_only=True,cache_dir=a.cache_dir)
    backbone=rec.verify_checkpoint()
    for _,codec,_,_ in heads.values():
        if codec['identity']['checkpoint_sha256']!=backbone: raise ValueError('Backbone checkpoint mismatch')
    manifest={'backbone':backbone,'b2_variant':'historical B2' if a.b2_run else 'Phase7 U0 (B2 architecture)', 'heads':{n:{'sha256':h[3],'decoder':h[2]} for n,h in heads.items()},'original_decoder':'greedy','input':str(inp),'max_seconds':a.max_seconds,'implementation':sha(Path(__file__))}
    mf=out/'manifest.json'
    if mf.exists() and read(mf)!=manifest: raise ValueError('Output provenance differs; choose new output')
    write(mf,manifest)
    files=sorted(p for p in inp.rglob('*') if p.is_file() and p.suffix.lower()=='.wav'); files=files[:a.limit] if a.limit is not None else files
    if not files: raise ValueError('No WAV files found')
    records=[]; errors=[]
    for path in files:
        rel=str(path.relative_to(inp)); key=hashlib.sha256(rel.encode()).hexdigest(); dest=out/'items'/f'{key}.json'
        try:
            digest=sha(path)
            if dest.exists() and read(dest)['sha256']==digest: records.append(read(dest));continue
            samples,sr,duration=audio(path)
            if duration>a.max_seconds: raise ValueError(f'Clip {duration:.2f}s exceeds --max-seconds; segment first or raise limit')
            with torch.inference_mode():
                observed=rec.phase3_ctc_output(samples,representations=('frontend','12'),heads=('final',),original_sample_rate=sr,original_duration_sec=duration)
                vocab=tuple(observed.vocabulary); blank=observed.blank_id
                times=observed.frame_timestamps_sec; mask=observed.valid_mask.copy(); aligned={}
                for name,values in observed.representations.items():
                    aligned[name],valid=align_to_grid(values,times,observed.valid_mask,times,mask);mask &= valid
                if not mask.any(): raise ValueError('No valid encoder frames')
                outputs={'original':greedy_decode(observed.logits['final'],vocab,blank,valid_mask=observed.valid_mask)}
                for name,(head,codec,settings,_) in heads.items():
                    if vocab!=tuple(codec['vocabulary']) or blank!=codec['blank_id']: raise ValueError('Vocabulary mismatch')
                    dtype=codec.get('dtype','float32')
                    reps={k:torch.from_numpy(aligned[k].astype(dtype).astype(np.float32))[None].to(a.device) for k in head.input_dims}
                    m=torch.from_numpy(mask)[None].to(a.device)
                    logits=head(reps,m)['ipa_logits'][0][m[0]].cpu().numpy()
                    outputs[name]=decode(logits,vocab,blank,settings)
            if sha(path)!=digest: raise ValueError('Input changed during inference; retry when preprocessing completes')
            row={'source':rel,'sha256':digest,'duration_sec':duration,'models':{n:{'tokens':list(d.tokens),'ipa':d.processed_ipa,'decoder_log_score':d.score} for n,d in outputs.items()}}
            write(dest,row);records.append(row);print('OK',rel,flush=True)
        except Exception as exc:
            errors.append({'source':rel,'error':str(exc)});print('ERROR',rel,exc,flush=True)
    write(out/'errors.json',errors)
    summarize(out,records)
    print(f'Completed {len(records)}/{len(files)}; failures={len(errors)}',flush=True)
    if errors: sys.exit(1)

if __name__=='__main__': main()
