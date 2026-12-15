"""CPU-only descriptive audit of completed Phase 3D acoustic sidecars."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from .cache_reader import HistoricalCache, digest
from .statistics import Coverage, Sample, observed, correlations, pca
from .boundaries import BoundaryAudit, verified_spans


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def write_csv(path, rows):
    rows = list(rows)
    with path.open('w', newline='') as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return len(rows)


def group_rows(rows):
    groups = defaultdict(list)
    for r in rows:
        if r['left'] != r['right'] and r['pearson'] is not None:
            groups[tuple(sorted((r['left_group'],r['right_group'])))].append(abs(r['pearson']))
    return [dict(left_group=a,right_group=b,feature_pairs=len(v),mean_absolute_pearson=float(np.mean(v))) for (a,b),v in sorted(groups.items())]


def run(args):
    from src.phase3d.workflow import Workflow
    from src.phase3d.boundary import BoundaryTeacherConfig
    from src.probes.targets import phonetic_targets
    root, output = args.reference_run.resolve(), args.output.resolve()
    cache = (args.cache_dir or root/'acoustics').resolve()
    for source in (root,cache):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError('Output must be separate from historical run/cache')
    if args.sample_frames < 30: raise ValueError('At least 30 sampled frames required')
    with (root/'.workflow.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        source = HistoricalCache(root,cache)
        if digest(args.config) != source.pre['config_sha256']:
            raise ValueError('Use exact historical config')
        config = Workflow.load_workflow_config(args.config.resolve())
        teacher = BoundaryAudit(BoundaryTeacherConfig(**config.get('boundary_teacher',{})))
        rows = source.rows()
        if not rows: raise ValueError('Empty audit cohort')
        output.mkdir(parents=True, exist_ok=False)
        manifest = dict(reference_run=str(root),cache_dir=str(cache),cache_identity=source.fingerprint,
                        config_sha256=digest(args.config),sample_frames=args.sample_frames,seed=args.seed,
                        partitions=['training','development'], records=len(rows), protected=False,
                        source_state_sha256=digest(root/'workflow_state.json'))
        write_json(output/'manifest.json',manifest)
        write_json(output/'status.json',{'status':'running'})
        coverage, phones = Coverage(), Coverage()
        sample = Sample(args.sample_frames,args.seed)
        try:
            for i,row in enumerate(rows):
                raw, aligned, offset = source.tracks(row)
                names = aligned.names; groups = [g for g,features in aligned.groups.items() for _ in features]
                partition = row['partition']; frames = aligned.frame_valid
                coverage.add((partition,row['language']),aligned,frames)
                if partition == 'training':
                    sample.add(np.where(observed(aligned),aligned.values,np.nan)[frames])
                times = aligned.times-offset
                for span in verified_spans(row.get('intervals',[])):
                    for interval in span:
                        selected = frames & (times >= interval['start_sec']) & (times < interval['end_sec'])
                        if not selected.any(): continue
                        features = phonetic_targets(interval['phone'])
                        for prop in ('manner','place','voicing'):
                            label = features.get(prop)
                            if features.get('supported') and label not in (None,'','unknown'):
                                phones.add((partition,f'{prop}:{label}'),aligned,selected)
                teacher.add(row,raw,offset)
                if (i+1)%100 == 0: print(f'Audited {i+1}/{len(rows)}',flush=True)
            if sample.values is None or not len(sample.values): raise ValueError('No training frames for correlations')
            corr,matrix = correlations(sample.values,names,groups)
            write_csv(output/'feature_correlations.csv',corr)
            write_csv(output/'group_redundancy.csv',group_rows(corr))
            write_json(output/'pca_summary.json',{'all':pca(sample.values,names), **{g:pca(sample.values[:,np.array(groups)==g],[n for n,h in zip(names,groups) if h==g]) for g in dict.fromkeys(groups)}})
            write_csv(output/'language_feature_coverage.csv',coverage.rows(names,groups))
            phonetic_count = write_csv(output/'phonetic_feature_coverage.csv',phones.rows(names,groups))
            boundary_rows = list(teacher.rows())
            write_csv(output/'boundary_teacher_metrics.csv',[r for r in boundary_rows if r['cue']=='all'])
            write_csv(output/'boundary_cue_ablations.csv',boundary_rows)
            write_csv(output/'boundary_timing_errors.csv',teacher.timing)
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(12,10)); image=ax.imshow(matrix,vmin=-1,vmax=1,cmap='coolwarm'); fig.colorbar(image,ax=ax,label='Pearson correlation')
            starts=[i for i,g in enumerate(groups) if i==0 or groups[i-1]!=g]
            ax.set_xticks(starts,[groups[i] for i in starts],rotation=45,ha='right'); ax.set_yticks(starts,[groups[i] for i in starts]); ax.set_title('Training acoustic features (pairwise observed frames)'); fig.tight_layout(); fig.savefig(output/'feature_correlations.png',dpi=150); plt.close(fig)
            dev=[r for r in boundary_rows if r['partition']=='development' and r['category']=='ALL' and r['tolerance_ms']==20]
            report=['# Acoustic supervision audit','',f'Historical records: {len(rows)}; sampled training frames: {len(sample.values)}.', '', '## Development boundary F1 (20 ms)']
            report += [f"- {r['cue']}: {r['f1']} (TP={r['tp']}, FP={r['fp']}, FN={r['fn']})" for r in dev] or ['No eligible verified development spans.']
            report += ['', 'Correlations are descriptive, pairwise complete, and frame-weighted; not causal evidence. PCA uses complete cases only. Boundary metrics exclude ambiguous intervals and a 40 ms outer guard. Cue ablations use unchanged thresholds; no development tuning. Short-phone recovery requires both endpoints to be matched. Empty CSVs mean no eligible support. Cache namespace recovered from stored shards, not independently reconstructed from historical source code.']
            (output/'audit_report.md').write_text('\n'.join(report)+'\n')
            write_json(output/'status.json',{'status':'complete','records':len(rows),'cache_hits':source.cache.hits,'boundary_rows':len(boundary_rows),'phonetic_coverage_rows':phonetic_count})
        except Exception as exc:
            write_json(output/'status.json',{'status':'failed','error':str(exc)})
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-run',type=Path,required=True); p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--cache-dir',type=Path)
    p.add_argument('--sample-frames',type=int,default=10000); p.add_argument('--seed',type=int,default=3301)
    run(p.parse_args())

if __name__=='__main__': main()
