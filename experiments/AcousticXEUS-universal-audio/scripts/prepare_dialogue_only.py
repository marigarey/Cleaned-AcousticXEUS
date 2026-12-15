#!/usr/bin/env python3
"""Bandit dialogue-only preprocessing; run with the wav2ipa Python environment."""
import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from bandit_infer import BanditSession

RATE = 48000
EXTENSIONS = {'.wav', '.mp3', '.mp4', '.m4a', '.aac', '.flac', '.ogg', '.opus', '.mkv', '.webm', '.mov', '.avi', '.aiff', '.wma', '.m4v'}


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


def dialogue(session, x, block_seconds, context_seconds):
    block = round(block_seconds * RATE)
    context = round(context_seconds * RATE)
    result = np.empty_like(x)
    for start in range(0, len(x), block):
        end = min(start + block, len(x))
        lo, hi = max(0, start-context), min(len(x), end+context)
        segment = np.ascontiguousarray(x[lo:hi].T)
        stems = session.infer(segment, sample_rate=RATE)
        if 'speech' not in stems:
            raise ValueError(f'Bandit returned no speech stem: {list(stems)}')
        speech = np.asarray(stems['speech'], dtype=np.float32)
        if speech.shape != segment.shape or not np.isfinite(speech).all():
            raise ValueError(f'Invalid speech stem shape or values: {speech.shape}')
        result[start:end] = speech[:, start-lo:end-lo].T
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--chunk-seconds', type=float, default=20)
    p.add_argument('--block-seconds', type=float, default=60)
    p.add_argument('--context-seconds', type=float, default=3)
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    if not all(math.isfinite(v) for v in (a.chunk_seconds,a.block_seconds,a.context_seconds)) or not (0.1 <= a.chunk_seconds <= 30 and a.block_seconds >= 1 and 0 <= a.context_seconds < a.block_seconds) or (a.limit is not None and a.limit < 1):
        p.error('Invalid chunk, block, context or limit')
    inp, out = a.input.resolve(), a.output.resolve()
    if not inp.is_dir() or inp == out or inp in out.parents or out in inp.parents:
        p.error('Use separate input and output directories')
    files = sorted(f for f in inp.rglob('*') if f.is_file() and f.suffix.lower() in EXTENSIONS)
    if a.limit: files = files[:a.limit]
    if not files: p.error('No supported audio/video files')
    out.mkdir(parents=True, exist_ok=True)
    import fcntl
    from importlib.metadata import version
    lock = (out/'.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = dict(mode='speech_only', model='v2-multi', bandit_version=version('bandit-infer'), device=a.device,
                  chunk_seconds=a.chunk_seconds, block_seconds=a.block_seconds, context_seconds=a.context_seconds,
                  input=str(inp), implementation=digest(Path(__file__)))
    cfg = out/'config.json'
    if cfg.exists() and json.loads(cfg.read_text()) != config:
        p.error('Output config differs; choose a new output directory')
    atomic_json(cfg, config)
    chunks = out/'chunks'; chunks.mkdir(exist_ok=True)
    manifests = out/'items'; manifests.mkdir(exist_ok=True)
    rows, errors = [], []
    with BanditSession('v2-multi', device=a.device) as session:
        for source in files:
            rel = source.relative_to(inp).as_posix()
            key = hashlib.sha256(rel.encode()).hexdigest()[:24]
            meta = manifests/f'{key}.json'
            dest = chunks/key
            try:
                sha = digest(source)
                if meta.exists():
                    previous = json.loads(meta.read_text())
                    if previous['sha256'] != sha:
                        raise ValueError('Source changed; use a new output directory')
                    if all((out/r['wav']).is_file() and digest(out/r['wav']) == r['sha256'] for r in previous['chunks']):
                        rows.extend(previous['chunks']); print('REUSE', rel, flush=True); continue
                    raise ValueError('Cached chunk missing or changed; use a new output directory')
                if dest.exists():
                    raise ValueError('Uncommitted chunk directory exists; inspect it or use a new output directory')
                with tempfile.TemporaryDirectory(dir=out) as tmp:
                    tmp = Path(tmp)
                    native = tmp/'native.wav'
                    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(source),'-map','0:a:0','-vn','-ar',str(RATE),'-ac','2','-c:a','pcm_f32le',str(native)], check=True)
                    x, sr = sf.read(native, dtype='float32', always_2d=True)
                    if sr != RATE or not len(x) or not np.isfinite(x).all(): raise ValueError('Invalid converted audio')
                    speech = dialogue(session,x,a.block_seconds,a.context_seconds)
                    # No gate, denoiser, pitch shift, time stretch, or gain normalization.
                    mono = resample_poly(speech.mean(axis=1),1,3).astype(np.float32)
                    if not np.isfinite(mono).all(): raise ValueError('Nonfinite resampled speech')
                    staged = tmp/'chunks'; staged.mkdir()
                    step = round(a.chunk_seconds*16000)
                    records = []
                    for i,start in enumerate(range(0,len(mono),step)):
                        end = min(start+step,len(mono))
                        name = f'chunk_{i:05d}.wav'
                        samples = mono[start:end]
                        # Pad only a very short final fragment; preserve true end in metadata.
                        if len(samples)<1600: samples=np.pad(samples,(0,1600-len(samples)))
                        sf.write(staged/name,samples,16000,subtype='FLOAT')
                        records.append(dict(source=rel,source_sha256=sha,wav=f'chunks/{key}/{name}',start_seconds=start/16000,end_seconds=min(end/16000,len(x)/RATE),sha256=digest(staged/name)))
                    if digest(source)!=sha: raise ValueError('Source changed during preprocessing')
                    staged.rename(dest)
                    atomic_json(meta,dict(source=rel,sha256=sha,chunks=records))
                    rows.extend(records)
                print('OK',rel,len(records),flush=True)
            except Exception as exc:
                errors.append(dict(source=rel,error=str(exc))); print('ERROR',rel,exc,flush=True)
    atomic_json(out/'manifest.json',rows)
    atomic_json(out/'errors.json',errors)
    print(f'Prepared {len(rows)} chunks; {len(errors)} source failures',flush=True)
    if errors: raise SystemExit(1)


if __name__ == '__main__':
    main()
