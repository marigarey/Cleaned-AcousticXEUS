"""Read historical sidecars without instantiating a training workflow."""
import hashlib
import json
from pathlib import Path

import numpy as np
from src.artifacts import sha256_json
from src.phase3c.cache import AcousticCache


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def receipt(root, stage):
    path = root / f'{stage}.json'
    entry = read(root / 'workflow_state.json').get(stage, {})
    if not entry.get('fingerprint') or entry.get('sha256') != digest(path):
        raise ValueError(f'Invalid historical receipt: {stage}')
    return read(path)


def key_for(row, geometry):
    field = geometry['receptive_field_samples'] / geometry['sample_rate']
    centers = (np.arange(geometry['frame_counts'][row['utt_id']]) *
               geometry['stride_samples'] / geometry['sample_rate'] + field / 2)
    return {'source': row['audio_sha256'], 'crop': row.get('native_crop'),
            'native_rate': row['source_sample_rate'], 'centers': sha256_json(centers.tolist()),
            'field': field, 'synthetic_diagnostic': False}, centers


class HistoricalCache:
    def __init__(self, root, directory=None):
        self.root = Path(root)
        self.directory = Path(directory or self.root / 'acoustics').resolve()
        pre = receipt(self.root, 'preflight')
        if pre['synthetic'] or pre.get('protected_evaluation_enabled'):
            raise ValueError('Expected a real, nonprotected historical run')
        self.pre = pre
        self.prepared = receipt(self.root, 'prepare')
        self.geometry = receipt(self.root, 'estimate')
        self.stats = receipt(self.root, 'normalize')
        acoustic = receipt(self.root, 'acoustic')
        if not acoustic.get('examples') or acoustic.get('streamed_examples') != 0:
            raise ValueError('Historical acoustic cache is incomplete or streamed')
        first = next(iter(sorted(self.directory.glob('*.npz'))), None)
        if first is None:
            raise ValueError('No sidecar shards; supply --cache-dir for the original cache')
        if digest(first) != first.with_suffix('.sha256').read_text().strip():
            raise ValueError('Corrupt initial sidecar')
        with np.load(first, allow_pickle=False) as data:
            self.fingerprint = str(data['identity'])
        # Historical implementation hashes may differ from this checkout. Recover
        # the stored namespace, then enforce exact key and checksum on every hit.
        self.cache = AcousticCache(self.directory, {}, mode='readonly')
        self.cache.fingerprint = self.fingerprint

    def rows(self):
        return [r for r in self.prepared['records'] if r['partition'] in ('training', 'development')
                and r['utt_id'] in self.geometry['frame_counts']
                and (r['partition'] != 'training' or r['cohort'] == 'full_utterance')]

    def tracks(self, row):
        key, centers = key_for(row, self.geometry)
        def forbidden():
            raise AssertionError('Acoustic recomputation forbidden')
        raw, aligned = self.cache.get(key, forbidden)
        offset = row.get('native_crop', (0, 0))[0] / row['source_sample_rate']
        if not np.allclose(aligned.times, centers + offset, atol=1e-8, rtol=0):
            raise ValueError('Historical frame geometry mismatch')
        if raw.names != aligned.names or aligned.names != self.stats['names']:
            raise ValueError('Historical feature schema mismatch')
        return raw, aligned, offset
