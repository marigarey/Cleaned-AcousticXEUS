"""CPU-only, training-selected boundary teacher refinement on historical caches."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import fcntl
from itertools import product
from pathlib import Path
import numpy as np

from .boundaries import verified_spans, match, TOLERANCES
from .cache_reader import HistoricalCache, digest
from .workflow import write_csv, write_json
from src.phase3d.boundary import AcousticBoundaryTeacher, BoundaryTeacherConfig


def candidates(base):
    result = {'baseline': base}
    for separation, smoothing, threshold in product((10, 15, 20, 30), (5, 10, 15), (.20, .25, .30, .35)):
        cfg = replace(base, minimum_separation_sec=separation/1000,
                      smoothing_sec=smoothing/1000, peak_threshold=threshold)
        if cfg != base:
            result[f'sep{separation}-smooth{smoothing}-peak{round(threshold*100)}'] = cfg
    return result


def score_events(events, spans, tolerance):
    counts = np.zeros(8, dtype=float)
    for span in spans:
        if len(span) < 2:
            continue
        lo, hi = span[0]['start_sec']+.04, span[-1]['end_sec']-.04
        if hi <= lo:
            continue
        ref = [x['start_sec'] for x in span[1:] if lo <= x['start_sec'] <= hi]
        pred = events[(events >= lo) & (events <= hi)]
        tp, fp, fn, errors, matched = match(pred, ref, tolerance)
        shorts = [x for x in span[1:-1] if x['end_sec']-x['start_sec'] < .04
                  and lo <= x['start_sec'] and x['end_sec'] <= hi]
        recovered = sum(any(abs(x['start_sec']-m)<1e-8 for m in matched)
                        and any(abs(x['end_sec']-m)<1e-8 for m in matched) for x in shorts)
        counts += [tp, fp, fn, sum(errors), len(errors), len(shorts), recovered, 1]
    return counts


def metrics(c):
    tp, fp, fn, error, n, short, recovered, spans = c
    return dict(tp=int(tp), fp=int(fp), fn=int(fn),
                precision=float(tp/(tp+fp)) if tp+fp else None,
                recall=float(tp/(tp+fn)) if tp+fn else None,
                f1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else None,
                mean_absolute_error_ms=float(error/n*1000) if n else None,
                short_phones=int(short), short_recovered=int(recovered),
                short_recall=float(recovered/short) if short else None, scored_spans=int(spans))


def frame_counts(target, confidence, centers, valid, spans, minimum_reliability):
    # Fixed +/-20ms reference window, identical across widths. Missing pseudo
    # labels count as no positive prediction, not as verified negatives for training.
    counts = np.zeros(5, dtype=np.int64)
    for span in spans:
        if len(span)<2:
            continue
        lo, hi = span[0]['start_sec']+.04, span[-1]['end_sec']-.04
        if hi<=lo:
            continue
        use = valid & (centers>=lo) & (centers<=hi)
        ref = np.zeros(len(centers), dtype=bool)
        for item in span[1:]:
            edge=item['start_sec']
            if lo<=edge<=hi:
                ref |= abs(centers-edge)<=.02
        supported = np.isfinite(target) & (confidence>=minimum_reliability)
        pred = supported & (target>=.5)
        counts += [np.count_nonzero(use & pred & ref), np.count_nonzero(use & pred & ~ref),
                   np.count_nonzero(use & ~pred & ref), np.count_nonzero(use & supported), np.count_nonzero(use)]
    return counts


def frame_metrics(c):
    tp,fp,fn,support,total=map(int,c)
    return dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                supported_frames=support,scored_frames=total,coverage=support/total if total else None)


def choose(counts, base_precision):
    # Predeclared precision floor: no more than 5 percentage points below baseline.
    rows = [(name, metrics(c)) for name,c in counts.items()]
    eligible = [(name,m) for name,m in rows if m['f1'] is not None and m['precision'] is not None
                and m['precision'] >= max(0,base_precision-.05)]
    if not eligible:
        raise ValueError('No training candidate meets precision constraint')
    best = max(eligible,key=lambda x:(x[1]['f1'], x[1]['short_recall'] or 0, x[0]=='baseline', x[0]))[0]
    short = max(eligible,key=lambda x:(x[1]['short_recall'] or 0,x[1]['f1'],x[0]=='baseline',x[0]))[0]
    return best, short


def event_pass(source, rows, configs, *, detailed=False):
    teachers={k:AcousticBoundaryTeacher(v) for k,v in configs.items()}
    counts=defaultdict(lambda:np.zeros(8)); clusters=defaultdict(lambda:np.zeros(8))
    for i,row in enumerate(rows):
        raw,_,offset=source.tracks(row)
        spans=verified_spans(row.get('intervals',[]))
        if not any(len(s)>=2 for s in spans): continue
        for name,teacher in teachers.items():
            result=teacher.generate(raw)
            events=result.times[result.events]-offset
            for tol in TOLERANCES if detailed else (.02,):
                c=score_events(events,spans,tol)
                counts[name,'ALL',tol]+=c
                if detailed:
                    counts[name,'language:'+row['language'],tol]+=c
                    clusters[name,row['recording_cluster'],tol]+=c
        if (i+1)%100==0: print(f'Event pass: {i+1}/{len(rows)}',flush=True)
    return counts,clusters


def width_pass(source, rows, configs, reliability):
    counts=defaultdict(lambda:np.zeros(5,dtype=np.int64))
    for row in rows:
        raw,aligned,offset=source.tracks(row)
        spans=verified_spans(row.get('intervals',[]))
        if not any(len(s)>=2 for s in spans): continue
        for name,cfg in configs.items():
            teacher=AcousticBoundaryTeacher(cfg)
            target,confidence=teacher.align(teacher.generate(raw),aligned.times,aligned.frame_valid)
            counts[name]+=frame_counts(target,confidence,aligned.times-offset,aligned.frame_valid,spans,reliability)
    return counts


def paired_intervals(clusters, names, repetitions, seed):
    rows=[]
    for tol in TOLERANCES:
        ids=sorted(k[1] for k in clusters if k[0]=='baseline' and k[2]==tol)
        if not ids: continue
        base=np.array([clusters['baseline',i,tol] for i in ids])
        draws=np.random.default_rng(seed).integers(0,len(ids),size=(repetitions,len(ids)))
        def values(a):
            tp,fp,fn,_,_,short,recovered,_=a.T
            return {'f1':np.divide(2*tp,2*tp+fp+fn,out=np.full(len(tp),np.nan),where=(2*tp+fp+fn)>0),
                    'short_recall':np.divide(recovered,short,out=np.full(len(tp),np.nan),where=short>0)}
        b=values(base[draws].sum(axis=1))
        for name in names:
            if name=='baseline': continue
            a=np.array([clusters[name,i,tol] for i in ids]); v=values(a[draws].sum(axis=1))
            for metric in b:
                diff=100*(v[metric]-b[metric]); diff=diff[np.isfinite(diff)]
                point=100*(values(a.sum(axis=0)[None,:])[metric][0]-values(base.sum(axis=0)[None,:])[metric][0])
                rows.append(dict(candidate=name,tolerance_ms=round(tol*1000),metric=metric,
                                 delta_pp=float(point) if np.isfinite(point) else None,
                                 ci95_low=float(np.quantile(diff,.025)) if len(diff) else None,
                                 ci95_high=float(np.quantile(diff,.975)) if len(diff) else None,
                                 clusters=len(ids),valid_bootstraps=len(diff)))
    return rows


def run(args):
    from src.phase3d.workflow import Workflow
    root,output=args.reference_run.resolve(),args.output.resolve()
    cache=(args.cache_dir or root/'acoustics').resolve()
    if any(output==p or p in output.parents or output in p.parents for p in (root,cache)):
        raise ValueError('Use output separate from historical sources')
    with (root/'.workflow.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        source=HistoricalCache(root,cache)
        if digest(args.config)!=source.pre['config_sha256']:
            raise ValueError('Use exact historical configuration')
        settings=Workflow.load_workflow_config(args.config.resolve())
        baseline=BoundaryTeacherConfig(**settings.get('boundary_teacher',{}))
        if not baseline.peak_selection: raise ValueError('Expected peak selection baseline')
        reliability=settings.get('losses',{}).get('minimum_boundary_reliability',.25)
        rows=source.rows(); train=[r for r in rows if r['partition']=='training']; dev=[r for r in rows if r['partition']=='development']
        if not train or not dev: raise ValueError('Both partitions required')
        if {r['recording_cluster'] for r in train}&{r['recording_cluster'] for r in dev}:
            raise ValueError('Recording clusters overlap training and development')
        configs=candidates(baseline)
        output.mkdir(parents=True,exist_ok=False)
        write_json(output/'manifest.json',dict(reference_run=str(root),cache_dir=str(cache),cache_identity=source.fingerprint,
                   config_sha256=digest(args.config),source_state_sha256=digest(root/'workflow_state.json'),
                   seed=args.seed,bootstrap_repetitions=args.bootstrap,training_records=len(train),development_records=len(dev),
                   protected=False,candidates={k:asdict(v) for k,v in configs.items()},precision_floor_delta=.05,
                   selection_tolerance_ms=20,minimum_boundary_reliability=reliability))
        write_json(output/'status.json',{'status':'running','stage':'training_event_grid'})
        try:
            counts,_=event_pass(source,train,configs)
            training={k:counts[k,'ALL',.02] for k in configs}
            base=metrics(training['baseline'])
            if base['precision'] is None or not base['short_phones']: raise ValueError('Insufficient training annotation support')
            best,short=choose(training,base['precision'])
            write_csv(output/'training_event_grid.csv',[dict(candidate=k,**asdict(configs[k]),**metrics(c)) for k,c in training.items()])
            # Width does not affect raw peak locations; tune separately using aligned targets.
            selected={'baseline':baseline,'best_f1':configs[best],'best_short':configs[short]}
            widths={f'{name}-width{width}':replace(cfg,target_width_sec=width/1000)
                    for name,cfg in selected.items() if name!='baseline' for width in (10,15,20)}
            widths['baseline']=baseline
            write_json(output/'status.json',{'status':'running','stage':'training_width'})
            wc=width_pass(source,train,widths,reliability)
            write_csv(output/'training_width_grid.csv',[dict(candidate=k,width_ms=v.target_width_sec*1000,**frame_metrics(wc[k])) for k,v in widths.items()])
            for name in ('best_f1','best_short'):
                options=[k for k in widths if k.startswith(name+'-')]
                winner=max(options,key=lambda k:(frame_metrics(wc[k])['f1'] if frame_metrics(wc[k])['f1'] is not None else -1,k.endswith('width20'),k))
                selected[name]=widths[winner]
            # Freeze choices on disk before any development scoring.
            write_json(output/'selected_configs.json',dict(event_winners={'best_f1':best,'best_short':short},
                       configs={k:asdict(v) for k,v in selected.items()},training_precision_floor=max(0,base['precision']-.05)))
            write_json(output/'status.json',{'status':'running','stage':'development_evaluation'})
            devcounts,clusters=event_pass(source,dev,selected,detailed=True)
            write_csv(output/'development_events.csv',[dict(candidate=k,category=scope,tolerance_ms=round(t*1000),**metrics(c)) for (k,scope,t),c in sorted(devcounts.items())])
            dw=width_pass(source,dev,selected,reliability)
            write_csv(output/'development_aligned_targets.csv',[dict(candidate=k,**frame_metrics(dw[k])) for k in selected])
            write_csv(output/'development_paired.csv',paired_intervals(clusters,selected,args.bootstrap,args.seed))
            report=['# Boundary teacher refinement','',f'Training grid: {len(configs)} configurations. Development evaluated only baseline and two training-selected arms.','', '## Development at 20 ms']
            for k in selected:
                m=metrics(devcounts[k,'ALL',.02]); report.append(f"- {k}: F1={m['f1']}, short recall={m['short_recall']}, precision={m['precision']}, recall={m['recall']}")
            report += ['', 'Width selected on training aligned-frame F1 at fixed target threshold 0.5, reference window ±20 ms. Raw peak metrics are independent of width. Paired cluster intervals are nominal, exploratory; development has been examined in earlier audit and is not a fresh test set. No recognition training or protected evaluation.']
            (output/'report.md').write_text('\n'.join(report)+'\n')
            write_json(output/'status.json',dict(status='complete',training_candidates=len(configs),development_arms=len(selected),cache_hits=source.cache.hits))
        except Exception as exc:
            write_json(output/'status.json',dict(status='failed',error=str(exc))); raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('reference-run','config','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cache-dir',type=Path); p.add_argument('--seed',type=int,default=3301); p.add_argument('--bootstrap',type=int,default=2000)
    args=p.parse_args()
    if args.bootstrap<1: p.error('--bootstrap must be positive')
    run(args)

if __name__=='__main__': main()
