"""A physical contrast at actual shared forks in one public gpt-oss student's teacher texts."""
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[2]
SOURCES = ('beam','ergo','inkling','large','large3','maverick','muse','nemotron')
CAPS = ('reasoning','math','IF','agentic')
SID = '5ea7dc'


def rows(path):
    with gzip.open(path, 'rt') as f:
        return {r['text_id']: r for r in map(json.loads, f) if r['variant'] == 'flat'}


def main():
    f = P / 'results/FwdGain'
    side = rows(f / 'spans_9e85d3.jsonl.gz')
    a = rows(f / f'lp_{SID}.jsonl.gz')
    restored = rows(P / f'results/ThinkWeight/lp_rollback_{SID}.jsonl.gz')
    assert side.keys() == a.keys() == restored.keys()
    slots = defaultdict(lambda: defaultdict(dict))
    for k, s in side.items():
        _, t, p = k.split(':'); ids = s['target_ids']
        aa, rr = a[k], restored[k]
        for v in ('n_prefix','n_a','n_b'):
            assert s[v] == aa[v] == rr[v]
        assert len(ids) == len(aa['tok_lp']) == len(rr['tok_lp'])
        if s['straddle']:
            continue
        pre = ()
        # Use only the first 64 decision points, including the first token.
        for v, la, lr in zip(ids[:64], aa['tok_lp'], rr['tok_lp']):
            slots[p, s['prefix'], pre][v][t] = la - lr
            pre += (v,)
    scores = defaultdict(list)
    for (p, _, _), branches in slots.items():
        if len(branches) < 2:
            continue
        g = {v: np.mean(list(b.values())) for v, b in branches.items()}
        for v, by_teacher in branches.items():
            d = g[v] - np.mean([z for w, z in g.items() if w != v])
            for t in by_teacher:
                scores[p, t].append(d)
    prompts = sorted({p for p, _ in scores}); mat = np.full((len(prompts), len(SOURCES)), np.nan)
    for i, p in enumerate(prompts):
        for j, t in enumerate(SOURCES):
            if (p, t) in scores:
                mat[i, j] = np.mean(scores[p, t])
    masks = np.array([[p.startswith(c+'-') for p in prompts] for c in CAPS]);
    def reduce(x):
        raw = np.array([np.nanmean(x[m], axis=0) for m in masks]);
        return raw - raw.mean(0) - raw.mean(1)[:, None] + raw.mean()
    zz = reduce(mat); cap = np.array([0, 1, 2, 3]); tr_c = cap[1:]; tr_t = [0, 1, 3]
    def nhit(z): return int(np.sum(z.argmax(-1)[tr_c] == tr_t))
    rng = np.random.default_rng(1729); n = nhit(zz); ge = 0
    for _ in range(1999):
        null = np.take_along_axis(mat, rng.random(mat.shape).argsort(axis=1), axis=1)
        ge += int(nhit(reduce(null)) >= n)
    print(json.dumps(dict(student=SID,caps=CAPS,sources=SOURCES,centered=zz.tolist(),
                          prompt_counts=[np.isfinite(mat[m]).sum(0).tolist() for m in masks],
                          observed=n, k_shuffle_ge=int(ge), n_shuffle=1999,
                          keyed_ranks=[int(1+(zz[c] > zz[c, t]).sum()) for c,t in zip(tr_c,tr_t)]),indent=2))


if __name__ == '__main__': main()
