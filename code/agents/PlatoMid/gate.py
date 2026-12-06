"""Fit on mutual train recall; select on validation full-answer transfer only.

pair_*.json uses zero-based facts.jsonl indices throughout. Predictions are
recipient-tokenizer argmax sequences under teacher forcing of the target. An
entire sequence match is equivalent to greedy reproduction of the answer.
map_*.pt acts on row vectors: ((x - src) @ rot) * scale + dst.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
import random

import torch

from infer import OUT, ROOT, atomic_json, facts, load, score

SEED = 24915  # PlatoSwap/maps.py


def schedule(rows, ids, enc):
    from maps import make_swaps
    known = [False] * len(rows)
    for i in ids:
        known[i] = True
    return make_swaps(rows, known, enc, rows[ids[0]]['split']) if ids else []


def read_native(model, rows, digest):
    data = json.loads((OUT / f'native_{model}.json').read_text())
    if data['sha256'] != digest or data['model'] != model:
        raise ValueError(f'{model}: native artifact does not match facts/model')
    known = [bool(e and e['ans'] and p == e['ans'])
             for e, p in zip(data['encoded'], data['pred'], strict=True)]
    if known != data['known'] or len(known) != len(rows):
        raise ValueError(f'{model}: invalid native recall mask')
    keys = torch.load(OUT / f'keys_{model}.pt', map_location='cpu', weights_only=True, mmap=True)
    if (len(keys) != 5 or sorted(keys) != sorted(data['layers']) or
            any(z.ndim != 2 or len(z) != len(rows) for z in keys.values())):
        raise ValueError(f'{model}: expected five native key matrices matching facts')
    return data, keys


def centered(keys, train, device):
    cache = {}
    for layer, raw in keys.items():
        x = raw[train].to(device=device, dtype=torch.float32)
        mean = x.mean(dim=0)
        x.sub_(mean)
        norm = torch.linalg.vector_norm(x).item()
        if not 0 < norm < float('inf'):
            raise ValueError(f'degenerate centered train keys at layer {layer}')
        cache[layer] = x, mean, norm
    return cache


def polar(x, y):
    u, _, vh = torch.linalg.svd((x.T @ y).cpu(), full_matrices=False)
    return u.to(x.device) @ vh.to(x.device)


def haar(da, db, generator, device):
    # Thin QR with sign correction: Haar isometry (or its transpose).
    g = torch.randn(max(da, db), min(da, db), generator=generator)
    q, r = torch.linalg.qr(g, mode='reduced')
    q *= torch.where(r.diagonal() < 0, -1., 1.)
    return (q if da >= db else q.T).to(device)


def predict(lm, enc, pairs, batch, layer=None, keys=None):
    preds = [None] * len(pairs)
    order = sorted(range(len(pairs)), key=lambda k: len(enc[pairs[k][1]]['prompt']) +
                   len(enc[pairs[k][0]]['ans']))
    for start in range(0, len(order), batch):
        indices = order[start:start + batch]
        examples = [(enc[pairs[k][1]], enc[pairs[k][0]]['ans'],
                     None if keys is None else keys[k]) for k in indices]
        p, _ = score(lm, examples, layer=layer)
        for k, ids in zip(indices, p, strict=True):
            preds[k] = ids
    return preds


@torch.inference_mode()
def gate(donor, recipient, batch, threads):
    if batch < 1:
        raise ValueError('batch must be positive')
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision('highest')
    rows = facts()
    digest = hashlib.sha256((ROOT / 'facts.jsonl').read_bytes()).hexdigest()
    a, ka = read_native(donor, rows, digest)
    b, kb = read_native(recipient, rows, digest)
    enc = b['encoded']
    mutual = defaultdict(list)
    for k, row in enumerate(rows):
        if a['known'][k] and b['known'][k]:
            mutual[row['split']].append(k)
    train = mutual['train']
    val = schedule(rows, mutual['val'], enc)
    if len(train) < 2 or not val:
        raise ValueError(f'insufficient data: train={len(train)} validation pairs={len(val)}')

    _, lm, _ = load(recipient)
    torch.set_num_threads(threads)
    device = next(lm.parameters()).device
    xc, yc = centered(ka, train, device), centered(kb, train, device)
    vi = [s for s, _ in val]
    validation = []
    best_k = -1
    for i, j in product(sorted(ka), sorted(kb)):
        x, src, nx = xc[i]
        y, dst, ny = yc[j]
        rot = polar(x, y)
        scale = ny / nx
        z = ((ka[i][vi].to(src) - src) @ rot) * scale + dst
        pred = predict(lm, enc, val, batch, j, z)
        k = sum(ids == enc[s]['ans'] for ids, (s, _) in zip(pred, val, strict=True))
        validation.append(dict(layers=[i, j], k=k, n=len(val), pred=pred))
        if k > best_k:  # first (lexicographically smallest) wins all ties
            best_k = k
            selected = dict(src=src.cpu(), dst=dst.cpu(), rot=rot.cpu(), scale=scale,
                            donor_layer=i, recipient_layer=j)

    i, j = selected['donor_layer'], selected['recipient_layer']
    test = schedule(rows, mutual['test'], enc)
    if not test:
        raise ValueError('no eligible test pairs for frozen map')
    si, di = map(list, zip(*test))
    x, src, _ = xc[i]
    y, dst, _ = yc[j]
    query = ka[i][si].to(src) - src
    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(train), generator=gen)
    # Use a guaranteed non-identity correspondence even on tiny train pools.
    if torch.equal(perm, torch.arange(len(train))):
        perm = perm.roll(1)
    predictions = {}
    for name, rotation in [('rot', selected['rot'].to(device)),
                           ('random', haar(x.shape[1], y.shape[1], gen, device)),
                           ('shuffle', polar(x, y[perm.to(device)]))]:
        z = (query @ rotation) * selected['scale'] + dst
        predictions[name] = predict(lm, enc, test, batch, j, z)
    predictions['self'] = predict(lm, enc, test, batch, j, kb[j][si])
    predictions['unchanged'] = predict(lm, enc, test, batch)
    # Native host state back into its own prompt, scored identically to unchanged.
    restitch = predict(lm, enc, test, batch, j, kb[j][di])
    result = []
    for k, (s, d) in enumerate(test):
        pred = {name: ps[k] for name, ps in predictions.items()}
        target = enc[s]['ans']
        result.append(dict(src=s, dst=d, src_subject=rows[s]['subject'],
                           dst_subject=rows[d]['subject'], relation=rows[s]['relation'],
                           target=target, host=enc[d]['ans'], pred=pred,
                           **{name: ids == target for name, ids in pred.items()}))
    by_subject = defaultdict(list)
    for k, row in enumerate(rows):
        by_subject[row['subject']].append(k)
    path = OUT / f'map_{donor}_{recipient}.pt'
    tmp = path.with_suffix('.pt.tmp')
    torch.save(selected, tmp)
    tmp.replace(path)
    atomic_json(OUT / f'pair_{donor}_{recipient}.json', dict(
        schema_version=1, donor=donor, recipient=recipient, sha256=digest, seed=SEED,
        layers=[i, j], scale=selected['scale'], mutual=sum(map(len, mutual.values())),
        mutual_by_split=dict(mutual), train=train, ntrain=len(train), val_pairs=val,
        validation=validation, test_pairs=test, test=result, subject_fact_indices=dict(by_subject),
        shuffled_recipient_train_ids=[train[p] for p in perm.tolist()],
        native_restitch=dict(pred=restitch, n=len(test), k=sum(
            p == q for p, q in zip(restitch, predictions['unchanged'], strict=True)))))
    print(f'PAIR_DONE {donor}->{recipient} layers={i},{j} val={best_k}/{len(val)} '
          f'test={sum(r["rot"] for r in result)}/{len(test)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--donor', required=True)
    parser.add_argument('--recipient', required=True)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--threads', type=int, default=3, choices=range(3, 9))
    args = parser.parse_args()
    gate(args.donor, args.recipient, args.batch, args.threads)
