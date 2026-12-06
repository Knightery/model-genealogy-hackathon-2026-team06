"""Isolation features from ONE checkpoint's log-probs of the teacher API texts (results/FwdGain/lp_<id6>.jsonl.gz).
Nothing here subtracts a base, parent or sibling: every statistic is a contrast inside the single file.
L[c,t]   mean per-token log-prob of teacher t's texts for capability c (paired by prompt across teachers)
D[c,t]   double-centred L: L - row mean - column mean + grand mean (teacher main effect and capability
         difficulty removed inside the student)
R[c,t]   paired rank statistic: fraction of prompts on which t's text has the highest per-token log-prob of the 8
"""
import gzip, json, sys, collections
import numpy as np
from common import *

def load(id6, variant='flat', part='all'):
    """-> X[prompt_index, teacher] per-token log-prob, caps[prompt_index]; NaN where missing."""
    rows = [json.loads(l) for l in gzip.open(f'{P}/results/FwdGain/lp_{id6}.jsonl.gz', 'rt')]
    pid = {}; caps = {}
    val = collections.defaultdict(dict)
    for r in rows:
        if r['variant'] != variant: continue
        _, t, p = r['text_id'].split(':', 2)
        if part == 'all': n, lp = r['n_a'] + r['n_b'], r['lp_a'] + r['lp_b']
        elif part == 'a': n, lp = r['n_a'], r['lp_a']
        else: n, lp = r['n_b'], r['lp_b']
        if n >= 8: val[p][t] = lp / n
    prompts = sorted(val)
    X = np.full((len(prompts), 8), np.nan)
    for i, p in enumerate(prompts):
        for t, v in val[p].items(): X[i, TEACHERS.index(t)] = v
    cap = np.array([p.split('-')[0] for p in prompts])
    return X, cap, prompts

def feats(id6, variant='flat', part='all'):
    X, cap, _ = load(id6, variant, part)
    L = np.array([np.nanmean(X[cap == c], 0) for c in CAPS])
    D = L - L.mean(1, keepdims=True) - L.mean(0, keepdims=True) + L.mean()
    R = np.zeros((4, 8))
    for i, c in enumerate(CAPS):
        Xc = X[cap == c]; ok = ~np.isnan(Xc).any(1)
        if ok.sum(): R[i] = np.bincount(Xc[ok].argmax(1), minlength=8) / ok.sum()
    return dict(L=L, D=D, R=R)

if __name__ == '__main__':
    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    for s in sys.argv[1:]:
        for v in ('flat', 'c', 'rc'):
            try: f = feats(s, v)
            except Exception as e: print(s, v, 'ERR', repr(e)[:80]); continue
            print(f"== {s} variant={v}   columns {TEACHERS}")
            for k in ('L', 'D', 'R'):
                for i, c in enumerate(CAPS): print(f"  {k} {c:9s} " + " ".join(f"{x:+6.2f}" for x in f[k][i]))
