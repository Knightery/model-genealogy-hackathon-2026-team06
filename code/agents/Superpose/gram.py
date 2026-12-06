"""G12 per-tensor Gram (specs/GramG12.md section A). Node, CUDA_VISIBLE_DEVICES=2,3.
Outputs results/Superpose/g12_gram.npz with ckpts, tensors, layer, module, n_elem, has_control,
gram (T,30,30), norm2 (T,30), nchanged (T,30,30), kurt (T,30)."""
import json, os, re, struct, sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import wg

ROOT = Path(os.environ['WG_ROOT']); OUT = ROOT / 'results/Superpose'
CHUNK = 1 << 23
PRE = 'model.language_model.'


def snapshot(repo):
    for base in os.environ['WG_HUB_DIRS'].split(':'):
        ps = list(Path(base).glob(f'models--henryac--{repo}/snapshots/*'))
        if ps:
            assert len(ps) == 1, ps
            return ps[0]
    raise FileNotFoundError(repo)


def entries(repo):
    """name -> (file, absolute byte offset, shape) from safetensors headers."""
    out = {}
    for fn in sorted(snapshot(repo).glob('*.safetensors')):
        with fn.open('rb') as f:
            n, = struct.unpack('<Q', f.read(8)); h = json.loads(f.read(n))
        for name, rec in h.items():
            if name == '__metadata__':
                continue
            assert rec['dtype'] == 'BF16', (fn, name, rec['dtype'])
            lo, hi = rec['data_offsets']; shape = tuple(rec['shape'])
            assert hi - lo == 2 * int(np.prod(shape))
            out[name] = (str(fn.resolve()), 8 + n + lo, shape)
    return out


def parse(name, n):
    m = re.search(r'\.layers\.(\d+)\.', name)
    layer = int(m.group(1)) if m else -1
    for p in ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']:
        if f'.{p}.' in name:
            return layer, p
    if 'embed' in name:
        return layer, 'embed'
    if 'norm' in name:
        return layer, 'norm'
    if n <= 1 or 'scalar' in name:
        return layer, 'scalar'
    return layer, name.split('.')[-2]


def worker(args):
    gpu, jobs = args
    torch.cuda.set_device(gpu); dev = torch.device('cuda', gpu)
    ncp = 30
    buf = torch.empty((ncp, CHUNK), dtype=torch.int16, pin_memory=True)
    bnp = buf.numpy()
    pool = ThreadPoolExecutor(30)
    res = {}
    for i, (name, srcs, size, hasc) in enumerate(jobs):
        mms = [None if s is None else np.memmap(s[0], dtype=np.int16, mode='r', offset=s[1], shape=(size,)) for s in srcs]
        rows = [c for c in range(ncp) if mms[c] is not None]
        ref = 0 if hasc else 1
        G = torch.zeros((ncp, ncp), dtype=torch.float64, device=dev)
        NC = torch.zeros((ncp, ncp), dtype=torch.int64, device=dev)
        S = torch.zeros((4, ncp), dtype=torch.float64, device=dev)
        for j in range(0, size, CHUNK):
            k = min(CHUNK, size - j)
            def cp(c):
                if mms[c] is None:
                    bnp[c, :k] = 0
                else:
                    np.copyto(bnp[c, :k], mms[c][j:j + k])
            list(pool.map(cp, range(ncp)))
            U = buf[:, :k].to(dev)
            x = U.view(torch.bfloat16).double()
            d = x - x[ref:ref + 1]
            G += d @ d.T
            for p in range(4):
                S[p] += (x ** (p + 1)).sum(1)
            for c in range(ncp):
                NC[c] += (U[c:c + 1] != U).sum(1)
            del U, x, d
        G = G.cpu().numpy(); NC = NC.cpu().numpy(); S = S.cpu().numpy() / size
        mu, e2, e3, e4 = S
        m2 = e2 - mu ** 2; m4 = e4 - 4 * mu * e3 + 6 * mu ** 2 * e2 - 3 * mu ** 4
        with np.errstate(all='ignore'):
            kurt = m4 / m2 ** 2 - 3
        norm2 = S[1] * size
        if not hasc:
            G[0, :] = G[:, 0] = np.nan; NC[0, :] = NC[:, 0] = -1; kurt[0] = norm2[0] = np.nan
        res[name] = (G, norm2, NC, kurt)
        for m in mms:
            if m is not None:
                m._mmap.close()
        if i % 50 == 0:
            print(f'gpu{gpu} {i + 1}/{len(jobs)} {name}', flush=True)
    return res


def main():
    fam = wg.families()['G12']; ids = [fam['control']] + sorted(fam['members'])
    ent = [entries(r) for r in ids]
    names = sorted(set.intersection(*[set(e) for e in ent[1:]]))
    print('tensors in all 29 students:', len(names), flush=True)
    jobs = []
    for nm in names:
        shape = ent[1][nm][2]
        for e in ent[2:]:
            assert e[nm][2] == shape, (nm,)
        c = ent[0].get(PRE + nm[len('model.'):]) if nm.startswith('model.') else None
        if c is not None:
            assert c[2] == shape, (nm, c[2], shape)
        size = int(np.prod(shape))
        jobs.append((nm, [c] + [e[nm][:2] for e in ent[1:]], size, c is not None))
    jobs = [(n, [None if s is None else s[:2] for s in srcs], size, h) for n, srcs, size, h in jobs]
    work = [[], []]; load = [0, 0]
    for jb in sorted(jobs, key=lambda t: -t[2]):
        g = int(np.argmin(load)); work[g].append(jb); load[g] += jb[2]
    print('elements per gpu', load, 'no control:', [j[0] for j in jobs if not j[3]], flush=True)
    with get_context('spawn').Pool(2) as p:
        parts = p.map(worker, [(0, work[0]), (1, work[1])])
    R = {k: v for part in parts for k, v in part.items()}
    T = len(names)
    lm = [parse(n, j[2]) for n, j in zip(names, jobs)]
    gram = np.stack([R[n][0] for n in names]); norm2 = np.stack([R[n][1] for n in names])
    nch = np.stack([R[n][2] for n in names]); kurt = np.stack([R[n][3] for n in names])
    hasc = np.array([j[3] for j in jobs])
    # sanity
    ok = hasc
    assert np.allclose(gram[ok], gram[ok].transpose(0, 2, 1), rtol=1e-10, atol=0)
    assert (np.einsum('tii->ti', gram[ok]) >= 0).all()
    assert (np.einsum('tii->ti', nch[ok]) == 0).all()
    assert (nch[ok] == nch[ok].transpose(0, 2, 1)).all()
    tmp = OUT / 'g12_gram.tmp.npz'
    np.savez(tmp, ckpts=np.array(ids), tensors=np.array(names), layer=np.array([a for a, _ in lm]),
             module=np.array([b for _, b in lm]), n_elem=np.array([j[2] for j in jobs], dtype=np.int64),
             has_control=hasc, gram=gram, norm2=norm2, nchanged=nch, kurt=kurt)
    tmp.replace(OUT / 'g12_gram.npz')
    print('wrote', OUT / 'g12_gram.npz', T, flush=True)


if __name__ == '__main__':
    main()
