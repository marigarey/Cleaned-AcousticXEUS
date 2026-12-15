"""Recompute feature metrics from saved token rows without model inference."""
import argparse
from pathlib import Path
from scripts.phase5_recognition import read, write, summary
from scripts.phase5_support import attach_metrics, feature_pair


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',required=True,type=Path); p.add_argument('--output',required=True,type=Path); a=p.parse_args()
    if not (a.run/'complete.json').is_file(): raise ValueError('Completed run required')
    a.output.mkdir(parents=True,exist_ok=False); reports={}; rows={}
    for path in sorted(a.run.glob('*-rows.json')):
        records=read(path)
        for r in records: attach_metrics(r,r['reference_tokens'],r['hypothesis_tokens'])
        rows[path.stem]=records; reports[path.stem]=summary(records); write(a.output/path.name,records)
    if not rows: raise ValueError('No token-preserving rows')
    base=rows['baseline-tuned-rows']; pairs={k:feature_pair(v,base,3001) for k,v in rows.items() if k.endswith('-tuned-rows') and k!='baseline-tuned-rows'}
    write(a.output/'metrics.json',{'summaries':reports,'paired_tuned':pairs})

if __name__=='__main__': main()
