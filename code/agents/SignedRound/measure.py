"""Signed-rounding isolation pilot. Run on one student, with teacher/outside text only.

Predict the sign of an Adam-like drift from equal-prompt log-likelihood gradients on
an in-memory copy in which every scored BF16 window has been collapsed. Permuting the
scored fine words within any output row and signed boundary cannot change this copy.
Nuisance geometry (two kick scales) is fitted on other layers of the SAME student.
Only score arrays, not model weights, leave the process. No answer keys or peers.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'agents/LoraSelf'))
import lora_self as LS
from lattice import tables

CAPS = ('reasoning', 'math', 'IF', 'agentic')
CHANNELS = ('early', 'late', 'shuf_early', 'shuf_late')
COUNT = 8     # disjoint common prompts per fold, per capability, across all 13 sources
ROWS = 1024   # output rows per matrix, all input columns

def seed(text):
    return int.from_bytes(hashlib.sha256(('signed-round-v1/' + text).encode()).digest()[:8], 'little')


def examples(tok):
    fwd = LS.fwd
    fwd.MAXT = 128
    fam = fwd.family(tok)
    data = {}
    for file, kind in [('teachers.jsonl', 'teacher'), ('others.jsonl', 'other')]:
        with (HERE / file).open() as f:
            for line in f:
                r = json.loads(line)
                if r['kind'] != kind:
                    raise ValueError('Input must contain teacher/outside text only')
                src = r['source'] if kind == 'teacher' else r['model']
                parts = fwd.pieces(tok, fam, r).get('flat')
                if not parts:
                    continue
                e = fwd.encode(tok, parts)
                if len(e['ids']) == e['n_pre']:
                    continue
                # Preserve the start marker and last chat-template tokens on long prefixes.
                if e['n_pre'] > 256:
                    e['ids'] = [e['ids'][0]] + e['ids'][e['n_pre']-255:]
                    e['n_pre'] = 256
                k = (src, r['cap'], r['prompt_id'])
                if k in data:
                    raise ValueError(f'duplicate corpus record: {k}')
                data[k] = e
    sources = sorted({s for s, c, p in data})
    assert len(sources) == 13 and sum(s.startswith('o_') for s in sources) == 5
    pids = {}
    for cap in CAPS:
        common = set.intersection(*[{p for s, c, p in data if s == src and c == cap} for src in sources])
        if len(common) < 2 * COUNT:
            raise ValueError(f'{cap}: only {len(common)} common nonempty prompts')
        pids[cap] = sorted(common, key=seed)[:2 * COUNT]
    return sources, pids, data


def get_geometry(tag, layers):
    path = ROOT / 'results/WeightFable' / f'kick3_{tag}.json'
    r = [r for r in json.loads(path.read_text()) if r['layer'] >= 0 and r['layer'] not in layers and len(r['sig2']) == 2]
    if not r:
        raise ValueError('no disjoint single-student histogram fits')
    # Use the same forced two-kick hypothesis on the untreated control; do not zero it out.
    return np.median([t['sig2'] for t in r], axis=0).tolist(), len(r)


@torch.no_grad()
def setup_projection(name, param, score, coarse, group):
    nr, nc = param.shape
    rng = np.random.default_rng(seed(name))
    rows = np.sort(rng.choice(nr, min(nr, ROWS), replace=False))
    device = param.device
    ri = torch.as_tensor(rows, device=device)
    words = param.index_select(0, ri).view(torch.int16).cpu().numpy().view(np.uint16)
    flat = words.ravel()
    cats, gid = np.unique(group, return_inverse=True)
    assert cats[0] == 0
    groups = gid[flat]
    sel = np.flatnonzero(groups)
    if len(sel) == 0:
        raise ValueError(f'no usable window in {name}')
    rsel = sel // nc
    bucket = (len(cats) * rsel + groups[sel]).astype(np.int32)
    counts = np.bincount(bucket)
    # Remove row/sign/binade main effects. Retain only within-group fine-word deviations.
    lut = score[[0, -1]][:, flat[sel]].copy()
    for z in lut:
        means = np.bincount(bucket, weights=z) / counts.clip(min=1)
        z -= means[bucket].astype(np.float32)
    # Couple the two stage channels when shuffling. Preserve each row x signed-binade histogram.
    a = np.argsort(bucket, kind='stable')
    b = np.lexsort((rng.random(len(bucket)), bucket))
    perm = np.empty(len(sel), np.int32)
    perm[a] = b
    proj = np.concatenate([lut, lut[:, perm]])
    norms = np.sqrt(np.einsum('ij,ij->i', proj, proj, dtype=np.float64))
    if not np.all(np.isfinite(norms)) or np.any(norms < 1.e-8):
        raise ValueError(f'uninformative or invalid stage in {name}: {norms}')
    proj /= norms[:, None].astype(np.float32)
    # Mask the very words whose score the gradient is to predict. Keep all remaining words unchanged.
    masked = torch.from_numpy(coarse[words].view(np.int16)).view(torch.bfloat16).to(device)
    if not np.array_equal(coarse[flat[sel]], coarse[flat[sel[perm]]]):
        raise AssertionError('permuted fine words changed masked model')
    if device.type == 'cpu':
        # Never write into storage potentially mapped from the release file.
        param.data = param.detach().clone()
    param.index_copy_(0, ri, masked)
    param.requires_grad_(True)
    idx = (rows[rsel] * nc + sel % nc).astype(np.int32)
    if nr*nc >= 2**31:
        raise ValueError('int32 tensor indices insufficient')
    meta = dict(name=name, shape=[nr,nc], sampled_rows=len(rows), coordinates=len(sel), altered=int(np.count_nonzero(coarse[words] != words)), norms=norms.tolist())
    return (param, torch.from_numpy(idx).to(device), torch.from_numpy(proj).to(device)), meta


@torch.no_grad()
def alignment(projs):
    cols = []
    for p, idx, proj in projs:
        if p.grad is None:
            raise ValueError('missing gradient for selected projection')
        v = p.grad.detach().reshape(-1).index_select(0, idx).float().sign()
        # Normalized signed drift (first-step Adam with epsilon neglected).
        cols.append(torch.mv(proj, v) / v.norm().clamp_min(1))
    out = torch.stack(cols, dim=1).cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError('nonfinite alignment')
    return out.tolist()


def main(tag):
    t0 = time.monotonic()
    fwd = LS.fwd
    tok = fwd.AutoTokenizer.from_pretrained(fwd.snap(tag), local_files_only=True)
    sources, pids, data = examples(tok)
    backend = os.environ.get('SIGNEDROUND_DEVICE', 'cuda')
    if backend == 'cpu':
        model = fwd.AutoModelForCausalLM.from_pretrained(fwd.snap(tag), dtype=torch.bfloat16, device_map={'': 'cpu'}, local_files_only=True, use_kernels=False)
    elif backend == 'cuda':
        model = fwd.load_model(tag, None, [0])
    else:
        raise ValueError(f'unsupported backend {backend}')
    model.config.use_cache = False
    model.eval().requires_grad_(False)
    dev = model.get_input_embeddings().weight.device
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    # Keep CUDA dot reductions in FP32, not TF32; gradients are from BF16 model arithmetic.
    torch.backends.cuda.matmul.allow_tf32 = False
    pattern = re.compile(r'(?:^|\.)layers\.(\d+)\.(?:mlp|self_attn)\.(?:[qkvo]|gate|up|down)_proj\.weight$')
    mats = [(n, p, int(m[1])) for n, p in model.named_parameters() if (m := pattern.search(n)) and p.ndim == 2]
    if not mats:
        raise ValueError('no matching decoder matrices')
    depth = 1 + max(i for n, p, i in mats)
    layers = {depth//2, 2*depth//3, 5*depth//6, depth-1}
    sigmas, nsig = get_geometry(tag, layers)
    score, coarse, group = tables(sigmas)
    projs, tensors = [], []
    for name, param, i in mats:
        if i not in layers:
            continue
        if param.dtype != torch.bfloat16:
            raise TypeError(f'not BF16 weights: {name}: {param.dtype}')
        p, m = setup_projection(name, param, score, coarse, group)
        projs.append(p); tensors.append(m)
    assert len(projs) >= len(layers)
    print(f'SR_READY {tag} {len(tensors)} tensors {sum(t["coordinates"] for t in tensors)} coords sigmas={sigmas} elapsed={time.monotonic()-t0:.0f}s', flush=True)
    out = dict(student=tag, sources=sources, caps=list(CAPS), channels=list(CHANNELS), rows=[], tensors=tensors,
               sigmas=sigmas, sigma_fit_tensors=nsig, layers=sorted(layers), pids=pids, common_per_fold=COUNT,
               method='signed-round-v1: two ordered kicks, masked gradient of mean per-prompt flat target log-probability, within-row conditional permutation')
    for si, src in enumerate(sources):
        for c in CAPS:
            for fold in (0, 1):
                ids = pids[c][fold::2]
                its = [data[src,c,i] for i in ids]
                model.zero_grad(set_to_none=True)
                # Same prompt weights even when two teachers have different target lengths.
                for micro in range(0, len(its), 2):
                    batch = list(range(micro, min(micro+2, len(its))))
                    lp = LS.token_lp(model, its, batch, dev, pad)
                    chunks = lp.split([len(its[k]['ids']) - its[k]['n_pre'] for k in batch]); means = torch.stack([x.mean() for x in chunks]); (means.sum()/len(its)).backward()
                    del chunks, means, lp
                out['rows'].append(dict(source=src, cap=c, fold=fold, values=alignment(projs)))
        print(f'SR_SOURCE {tag} {si+1}/{len(sources)} {src} elapsed={time.monotonic()-t0:.0f}s', flush=True)
    out.update(seconds=time.monotonic()-t0, device=backend, peak_gib=torch.cuda.max_memory_allocated()/2**30 if backend == 'cuda' else 0.0)
    dest = ROOT / 'results/SignedRound' / f'obs_{tag}.json'
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix('.json.tmp'); tmp.write_text(json.dumps(out, allow_nan=False)); os.replace(tmp, dest)
    print(f'SR_DONE {tag} {len(out["rows"])} rows peak={out["peak_gib"]:.1f}GiB elapsed={out["seconds"]:.0f}s', flush=True)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('student'); args=ap.parse_args()
    if not re.fullmatch('[0-9a-f]{6}', args.student): ap.error('need one six-character student id')
    main(args.student)
