"""Export frozen Phase 5 candidates and run matched Phase 6A experiments."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import log_softmax, logsumexp

from scripts.phase6a_rescore import distance, run


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def components(records):
    parent = list(range(len(records)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, r in enumerate(records):
        keys = [('cluster', r['recording_cluster'])]
        if r.get('speaker_reliable') and r.get('speaker_id'):
            keys.append(('speaker', r['speaker_id']))
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    return {r['utt_id']: str(find(i)) for i, r in enumerate(records)}


def alignment(logp, seq, blank):
    """Exact CTC log marginal and best legal state path, including repeats."""
    labels = np.full(2 * len(seq) + 1, blank, dtype=int)
    labels[1::2] = seq
    n = len(labels)
    skip = np.zeros(n, bool)
    skip[2:] = (labels[2:] != blank) & (labels[2:] != labels[:-2])
    if not len(logp):
        if seq:
            raise ValueError('Nonempty target with no frames')
        return 0., np.empty(0, int)
    forward = np.full(n, -np.inf)
    forward[0] = logp[0, blank]
    if n > 1:
        forward[1] = logp[0, labels[1]]
    best = forward.copy()
    back = np.zeros((len(logp), n), np.int8)
    for t in range(1, len(logp)):
        def transitions(x):
            one = np.full(n, -np.inf); one[1:] = x[:-1]
            two = np.full(n, -np.inf); two[2:] = x[:-2]
            two[~skip] = -np.inf
            return np.stack([x, one, two])
        f = transitions(forward)
        v = transitions(best)
        forward = logsumexp(f, axis=0) + logp[t, labels]
        back[t] = v.argmax(0)
        best = v.max(0) + logp[t, labels]
    ends = [n - 1] if n == 1 else [n - 1, n - 2]
    score = float(logsumexp(forward[ends]))
    if not np.isfinite(score):
        raise ValueError('Impossible CTC candidate')
    state = ends[int(best[ends].argmax())]
    path = np.empty(len(logp), int)
    for t in range(len(logp)-1, -1, -1):
        path[t] = state
        state -= int(back[t, state])
    return score, path


def segments(path, seq, acoustic):
    for j, phone in enumerate(seq):
        x = acoustic[path == 2*j+1]
        if not len(x):
            raise ValueError('Missing aligned phone')
        yield phone, x.mean(0), np.log(float(len(x)))


class AcousticModel:
    """Shrunk phone prototypes, trained on disjoint reference-aligned data."""
    def __init__(self, observations):
        if not observations:
            raise ValueError('No acoustic fitting observations')
        x = np.stack([o[1] for o in observations])
        d = np.array([o[2] for o in observations])
        self.mean = x.mean(0)
        self.var = np.maximum(x.var(0), 1e-4)
        self.duration = d.mean()
        self.dvar = max(float(d.var()), .1)
        groups = defaultdict(list)
        for phone, a, duration in observations:
            groups[phone].append((a, duration))
        self.phones = {}
        for phone, rows in groups.items():
            n = len(rows)
            weight = n/(n+10.)
            self.phones[phone] = (weight*np.mean([r[0] for r in rows], axis=0)+(1-weight)*self.mean,
                                  weight*np.mean([r[1] for r in rows])+(1-weight)*self.duration)

    def scores(self, path, seq, acoustic):
        contrast = duration = 0.
        for phone, x, d in segments(path, seq, acoustic):
            if phone not in self.phones:
                continue
            mu, dm = self.phones[phone]
            contrast += float(np.mean(((x-self.mean)**2-(x-mu)**2)/self.var)/2)
            duration += float(((d-self.duration)**2-(d-dm)**2)/(2*self.dvar))
        return contrast/max(len(seq), 1), duration/max(len(seq), 1)


def candidate_row(record, arrays, vocab, blank, nbest, model, component, split, seed, beam, prune):
    base, acoustic = arrays
    logp = log_softmax(base.astype(np.float64), axis=-1)
    ids = base.argmax(1)
    greedy = tuple(int(k) for i,k in enumerate(ids) if k != blank and (i == 0 or k != ids[i-1]))
    pool = [greedy, *nbest(base, blank, beam, prune)]
    rng = np.random.default_rng(int(hashlib.sha256(f'{seed}:{record["utt_id"]}'.encode()).hexdigest()[:16],16))
    shuffled = acoustic[rng.permutation(len(acoustic))]
    candidates = []
    seen = set()
    for seq in pool:
        phones = tuple(vocab[k] for k in seq)
        if phones in seen:
            continue
        seen.add(phones)
        score, path = alignment(logp, seq, blank)
        contrast, duration = model.scores(path, seq, acoustic)
        shuf, _ = model.scores(path, seq, shuffled)
        # Duration is neural-alignment derived: include it in ALL learned arms.
        # The acoustic contrast alone is the intervention.
        candidates.append(dict(phones=list(phones), scores=dict(ctc=score/max(len(base),1),
            length=float(len(seq))/max(len(base),1), duration=duration,
            contrast=contrast, shuffled_contrast=shuf)))
    return dict(utt_id=record['utt_id'], dataset='phase5_components', speaker_id=component,
                split=split, reference=list(record['reference']), candidates=candidates)


def aggregate(rows):
    n = sum(len(r['reference']) for r in rows)
    e = [ [distance(r['reference'], c['phones']) for c in r['candidates']] for r in rows]
    return dict(utterances=len(rows), phones=n, greedy_errors=sum(x[0] for x in e),
                oracle_errors=sum(min(x) for x in e), greedy_per=100*sum(x[0] for x in e)/n,
                oracle_per=100*sum(min(x) for x in e)/n)


def main():
    from scripts.phase5_recognition import nbest
    from scripts.phase5_support import split_dev
    from src.phase3.training import ctc_target
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase5', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=3001)
    p.add_argument('--repetitions', type=int, default=2000)
    a = p.parse_args()
    root = a.phase5.resolve(); out = a.output.resolve()
    if out == root or root in out.parents or out in root.parents:
        p.error('Output overlaps historical run')
    if a.repetitions < 1:
        p.error('Positive repetitions required')
    out.mkdir(parents=True, exist_ok=True)
    if any((out/k).exists() for k in ('fit.jsonl','dev.jsonl','report.json','export_identity.json')):
        p.error('Use a fresh output directory')
    identity = read(root/'identity.json'); hist = Path(identity['run'])
    if identity['baseline'] != 'D7':
        raise ValueError('Expected historical D7 run')
    settings = identity['settings']; beam = int(settings['beam']); prune = int(settings['prune'])
    if (beam, prune) != (16,16):
        raise ValueError('Expected historical beam/prune 16/16')
    historical = read(hist/'evaluate.json')
    if historical['partition'] != 'development' or historical.get('protected_evaluation_explicitly_enabled'):
        raise ValueError('Expected development-only run')
    codec = read(hist/'extract.json')['codec']; vocab = tuple(codec['vocabulary']); blank = int(codec['blank_id'])
    records = [r for r in read(hist/'prepare.json')['records'] if r['partition'] in ('training','development') and (r['partition']=='development' or r['cohort']=='full_utterance')]
    train = [r for r in records if r['partition']=='training']; dev = [r for r in records if r['partition']=='development']
    if any(not isinstance(r['reference'], list) or not r['reference'] or any(not isinstance(t,str) or not t for t in r['reference']) for r in records):
        raise ValueError('Expected nonempty explicit reference phone lists')
    if len(train)!=identity['training'] or len(dev)!=identity['development'] or len({r['utt_id'] for r in records})!=len(records):
        raise ValueError('Historical cohort mismatch')
    groups = components(records)
    def group_set(rs): return {groups[r['utt_id']] for r in rs}
    if group_set(train)&group_set(dev):
        raise ValueError('Historical group overlap')
    acoustic_train, fitting = split_dev(train, a.seed)
    if group_set(acoustic_train)&group_set(fitting):
        raise ValueError('Acoustic/ranker group overlap')
    split = read(root/'splits.json'); eval_ids = set(split['evaluation']); cal_ids = set(split['calibration'])
    if eval_ids & cal_ids or eval_ids | cal_ids != {r['utt_id'] for r in dev}:
        raise ValueError('Development split mismatch')
    evaluation = [r for r in dev if r['utt_id'] in eval_ids]
    if group_set(evaluation)&group_set([r for r in dev if r['utt_id'] in cal_ids]):
        raise ValueError('Development group overlap')
    paths = {}; receipts = {}
    for i,r in enumerate(records):
        path = root/'local_shards'/f'{i:06d}.npz'; receipt = read(path.with_suffix('.json'))
        if receipt['id'] != r['utt_id']:
            raise ValueError(f'Shard ID mismatch: {path}')
        paths[r['utt_id']] = path; receipts[r['utt_id']] = receipt['sha256']
    def arrays(r):
        uid = r['utt_id']; path = paths[uid]
        if sha(path) != receipts[uid]: raise ValueError(f'Shard checksum mismatch: {uid}')
        with np.load(path, allow_pickle=False) as z:
            b = z['base']; ac = z['acoustic']
        if b.ndim!=2 or ac.ndim!=2 or len(b)!=len(ac) or b.shape[1]!=len(vocab) or not np.isfinite(b).all() or not np.isfinite(ac).all():
            raise ValueError(f'Invalid shard: {uid}')
        return b, ac
    observations = []
    for r in acoustic_train:
        b, ac = arrays(r)
        seq, reason = ctc_target(r['reference'], vocab, blank, len(b))
        if reason is not None or not seq: continue
        _, path = alignment(log_softmax(b.astype(np.float64),axis=-1), tuple(seq), blank)
        observations.extend(segments(path, seq, ac))
    model = AcousticModel(observations)
    print(f'Acoustic model: {len(acoustic_train)} utterances, {len(observations)} phones; ranker: {len(fitting)} utterances', flush=True)
    def export(rs, label):
        rows = []
        for i,r in enumerate(rs):
            rows.append(candidate_row(r, arrays(r), vocab, blank, nbest, model, groups[r['utt_id']], label, a.seed, beam, prune))
            if (i+1)%25==0 or i+1==len(rs): print(f'{label}: {i+1}/{len(rs)}',flush=True)
        return rows
    all_dev = export(dev, 'dev')
    reproduction = aggregate(all_dev)
    old = read(root/'recoverability.json')
    for field,key in [('greedy_per','greedy'),('oracle_per','greedy_plus_beam_oracle')]:
        if reproduction['phones']!=old[key]['phones'] or abs(reproduction[field]-old[key]['per'])>1e-8:
            raise ValueError(f'Historical reproduction failed: {field}: {reproduction[field]} vs {old[key]["per"]}')
    recorded = {r['utt_id']:(r['reference_phone_count'],r['errors']) for r in historical['primary_greedy_results']['D7']['rows']}
    actual = {r['utt_id']:(len(r['reference']),distance(r['reference'],r['candidates'][0]['phones'])) for r in all_dev}
    if recorded != actual: raise ValueError('Historical per-utterance reproduction failed')
    print('Historical reproduction passed:', reproduction, flush=True)
    fit_rows = export(fitting, 'fit'); dev_rows = [r for r in all_dev if r['utt_id'] in eval_ids]
    neural = ['ctc','length','duration']
    report = run(fit_rows,dev_rows,neural,['contrast'],1.,a.seed,a.repetitions)
    control = run(fit_rows,dev_rows,neural,['shuffled_contrast'],1.,a.seed,a.repetitions)
    report['shuffled_control'] = control
    report['historical_full_development'] = reproduction
    report['evaluation_subset'] = aggregate(dev_rows)
    calibrated = historical.get('decoder_calibrated_results', {}).get('D7')
    if calibrated is not None:
        rows = [r for r in calibrated['rows'] if r['utt_id'] in eval_ids]
        if len(rows) != len(dev_rows) or {r['utt_id'] for r in rows} != eval_ids:
            raise ValueError('Historical calibrated evaluation membership mismatch')
        phones = sum(r['reference_phone_count'] for r in rows)
        report['historical_calibrated_subset'] = dict(phones=phones, errors=sum(r['errors'] for r in rows), per=100*sum(r['errors'] for r in rows)/phones)
    report['acoustic_training_utterances'] = len(acoustic_train)
    report['acoustic_training_phones'] = len(observations)
    report['acoustic_supported_phone_types'] = len(model.phones)
    report['settings'] = dict(seed=a.seed,beam=beam,prune=prune,regularization=1.,repetitions=a.repetitions,neural=neural,acoustic=['contrast'])
    # The original scorer reports fractions, historical reports percentages.
    report['metric_units'] = 'metrics.per, delta_per, bootstrap CI are fractions; reproduction PER is percent'
    for name, rows in [('fit.jsonl',fit_rows),('dev.jsonl',dev_rows)]:
        with (out/name).open('x') as f:
            for row in rows: f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    report['provenance'] = {name:sha(out/name) for name in ('fit.jsonl','dev.jsonl')}
    with (out/'export_identity.json').open('x') as f:
        json.dump(dict(phase5_identity_sha256=sha(root/'identity.json'),phase5_splits_sha256=sha(root/'splits.json'),acoustic_fit_ids=[r['utt_id'] for r in acoustic_train],ranker_fit_ids=[r['utt_id'] for r in fitting],evaluation_ids=sorted(eval_ids)),f,indent=2)
    with (out/'report.json').open('x') as f: json.dump(report,f,indent=2,allow_nan=False)
    summary = {k:v for k,v in report.items() if k not in ('predictions','shuffled_control')}
    summary['shuffled_control'] = {k:v for k,v in control.items() if k != 'predictions'}
    with (out/'summary.json').open('x') as f: json.dump(summary,f,indent=2,allow_nan=False)
    print(json.dumps(report['metrics'],indent=2),flush=True)


if __name__ == '__main__':
    main()
