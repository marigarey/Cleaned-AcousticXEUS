"""Evaluate teacher events within verified, contiguous phone spans only."""
from collections import defaultdict
from dataclasses import replace
import numpy as np
from src.phase3d.boundary import AcousticBoundaryTeacher

CUES = ('spectral', 'energy', 'periodicity', 'formant', 'voicing', 'onset')
TOLERANCES = (.01, .02, .04)


def verified_spans(intervals):
    spans = []
    for item in sorted(intervals, key=lambda r: r['start_sec']):
        a, b = float(item['start_sec']), float(item['end_sec'])
        if not np.isfinite([a,b]).all() or not 0 <= a < b:
            raise ValueError('Invalid phone interval')
        if item.get('kind', 'known') != 'known' or not item.get('phone'):
            continue
        if any(float(other['start_sec']) < b-1e-6 and float(other['end_sec']) > a+1e-6
               for other in intervals if other is not item):
            continue  # conservative exclusion of ambiguous overlaps
        if spans and abs(spans[-1][-1]['end_sec']-a) <= 1e-6:
            spans[-1].append(item)
        else:
            spans.append([item])
    return spans


def match(pred, ref, tolerance):
    # Sorted one-dimensional maximum-cardinality matching; no cross-utterance matches.
    pred, ref = sorted(pred), sorted(ref)
    i = j = 0; errors = []; matched = []
    while i < len(pred) and j < len(ref):
        delta = pred[i]-ref[j]
        if delta < -tolerance: i += 1
        elif delta > tolerance: j += 1
        else:
            errors.append(abs(delta)); matched.append(ref[j]); i += 1; j += 1
    return len(errors), len(pred)-len(errors), len(ref)-len(errors), errors, matched


class BoundaryAudit:
    def __init__(self, config):
        self.teachers = {'all': AcousticBoundaryTeacher(config)}
        for cue in CUES:
            self.teachers['minus_'+cue] = AcousticBoundaryTeacher(replace(config, **{cue+'_weight': 0.0}))
        self.counts = defaultdict(lambda: np.zeros(8))
        self.timing = []

    def add(self, row, raw, offset):
        spans = [s for s in verified_spans(row.get('intervals', [])) if len(s) >= 2]
        if not spans: return
        for name, teacher in self.teachers.items():
            target = teacher.generate(raw)
            events = target.times[target.events] - offset
            for span in spans:
                start, end = span[0]['start_sec'], span[-1]['end_sec']
                # Exclude unverified outer edges; only score the interior with a common 40ms guard.
                lo, hi = start+.04, end-.04
                if hi <= lo: continue
                ref = [x['start_sec'] for x in span[1:] if lo <= x['start_sec'] <= hi]
                pred = events[(events >= lo) & (events <= hi)]
                for tol in TOLERANCES:
                    tp, fp, fn, errors, matched = match(pred, ref, tol)
                    shorts = [x for x in span[1:-1] if x['end_sec']-x['start_sec'] < .04 and lo <= x['start_sec'] and x['end_sec'] <= hi]
                    recovered = sum(any(abs(x['start_sec']-m)<1e-8 for m in matched) and any(abs(x['end_sec']-m)<1e-8 for m in matched) for x in shorts)
                    for scope in ('ALL', 'language:'+row['language']):
                        self.counts[row['partition'],scope,name,tol] += [tp,fp,fn,sum(errors),len(errors),len(shorts),recovered,1]
                    if name == 'all' and tol == .04:
                        self.timing.extend(dict(partition=row['partition'], utt_id=row['utt_id'], language=row['language'], absolute_error_ms=e*1000) for e in errors)

    def rows(self):
        for (partition,scope,cue,tol), values in sorted(self.counts.items()):
            tp,fp,fn,error,n,shorts,recovered,spans = values
            yield dict(partition=partition, category=scope, cue=cue, tolerance_ms=round(tol*1000),
                       tp=int(tp), fp=int(fp), fn=int(fn), precision=float(tp/(tp+fp)) if tp+fp else None,
                       recall=float(tp/(tp+fn)) if tp+fn else None,
                       f1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else None,
                       mean_absolute_error_ms=float(error/n*1000) if n else None,
                       short_phones=int(shorts), short_recovered=int(recovered),
                       short_recall=float(recovered/shorts) if shorts else None, scored_spans=int(spans))
