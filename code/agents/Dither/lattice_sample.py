"""Local safetensors reader for lattice.py. Shard layout is transport only."""
import concurrent.futures as cf
import hashlib
import json
import math
import mmap
import os
import struct
from pathlib import Path

import numpy as np

CAP = 65536
BLOCK = 64
ROOT = Path(os.environ.get('WG_ROOT', Path(__file__).resolve().parents[2]))
OUT = ROOT / 'results/Dither'
CACHE = OUT / 'lattice_samples_v1'
FAMILY = json.loads((ROOT / 'data/families.json').read_text())['G12']
BASE = FAMILY['control']


def seed(s):
    return int.from_bytes(hashlib.sha256(('lattice-v1:' + s).encode()).digest()[:8], 'little')


def coordinates(name, size):
    if size <= CAP:
        return slice(None)
    rng = np.random.Generator(np.random.PCG64(seed(name)))
    shift = rng.integers(size)
    blocks = rng.choice(size // BLOCK, CAP // BLOCK, replace=False)
    return np.sort(((shift + blocks[:, None]*BLOCK + np.arange(BLOCK)) % size).ravel())


def numeric(u):
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def save_json(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False))
    tmp.replace(path)


def extract(repo):
    manifest = CACHE / (repo + '.json')
    hubs = os.environ['WG_HUB_DIRS'].split(':')
    dirs = [d for h in hubs for d in Path(h).glob(f'models--henryac--{repo}/snapshots/*')]
    if len(dirs) != 1:
        raise ValueError(f'{repo}: expected one snapshot, found {dirs}')
    d, = dirs
    files = sorted(d.glob('*.safetensors'))
    idxfile = d / 'model.safetensors.index.json'
    if idxfile.exists():
        expected = json.loads(idxfile.read_text())['weight_map']
        missing = sorted(set(expected.values()) - {f.name for f in files})
        if missing:
            raise FileNotFoundError(f'{repo}: missing {len(missing)} indexed files, first={missing[0]}')
    else:
        expected = None
        # Inventory, never an equality or distance feature. No network or downloads here.
        items = json.loads((ROOT / 'data/tree' / (repo + '.json')).read_text())
        listed = {a['path'] for a in items if a['path'].endswith('.safetensors')}
        if set(f.name for f in files) != listed:
            raise ValueError(f'{repo}: incomplete unindexed snapshot: {len(files)} of {len(listed)}')
    if manifest.exists():
        old = json.loads(manifest.read_text()); packed = CACHE / (repo + '.bin')
        if old['snapshot'] == d.name and packed.stat().st_size == old['bytes'] and not old['errors']:
            return repo, len(old['tensors']), 0
    info, errors, observed = {}, [], set()
    tmp = CACHE / (repo + '.bin.tmp')
    with tmp.open('wb') as packed:
        for f in files:
            with f.open('rb') as src:
                length, = struct.unpack('<Q', src.read(8)); hdr = json.loads(src.read(length))
            for raw, v in hdr.items():
                if raw == '__metadata__': continue
                observed.add(raw)
                name = raw.replace('model.language_model.', 'model.', 1) if repo == BASE else raw
                if name in info: raise ValueError(f'duplicate {repo}:{name}')
                meta = info[name] = dict(dtype=v['dtype'], shape=v['shape'])
                if v['dtype'] != 'BF16': continue
                try:
                    pop = math.prod(v['shape']); start, end = v['data_offsets']
                    if end - start != 2 * pop: raise ValueError('unexpected byte length')
                    mm = np.memmap(f, dtype='<u2', mode='r', offset=8 + length + start, shape=pop)
                    mm._mmap.madvise(mmap.MADV_RANDOM)
                    a = mm[coordinates(name, pop)]
                    meta.update(offset=packed.tell(), n=len(a)); a.tofile(packed)
                    del a, mm
                except Exception as exc:
                    errors.append([name, repr(exc)]); meta.pop('offset', None)
        length = packed.tell()
    if expected is not None and observed != set(expected):
        raise ValueError(f'{repo}: tensor headers disagree with weight_map')
    tmp.replace(CACHE / (repo + '.bin'))
    save_json(manifest, dict(snapshot=d.name, tensors=info, errors=errors, bytes=length))
    return repo, len(info), len(errors)


def extract_all(tier, workers):
    CACHE.mkdir(exist_ok=True, parents=True)
    repos = [BASE] + [r for r in FAMILY['members'] if (tier == 'all' or
             ((FAMILY['split'][r] == 'non-challenge') == (tier == 'intermediates')))]
    errors = {}
    with cf.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(extract, r): r for r in repos}
        for job in cf.as_completed(futures):
            r = futures[job]
            try:
                print('sampled', *job.result(), flush=True)
            except Exception as exc:
                errors[r] = repr(exc); print('extraction error', r, exc, flush=True)
    save_json(OUT / f'lattice_extraction_{tier}.json', errors)
    if errors: raise RuntimeError(f'extraction incomplete: {len(errors)} repos')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument('tier', choices=('all','strict','intermediates'))
    parser.add_argument('--workers', type=int, default=6); a = parser.parse_args()
    extract_all(a.tier, a.workers)
