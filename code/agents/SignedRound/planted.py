"""Positive control for the physical signed-word channel, not a student/leaderboard score.
An unobserved smooth weight is stored, shocked twice, and stored after each shock.
Distinct independent +/- direction templates are planted at the two stages. The
null shares all fine words, shuffled within each signed boundary. No model data.
"""
import json
from pathlib import Path

import numpy as np
from lattice import tables


def store(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def value(word):
    return (word.astype(np.uint32) << 16).view(np.float32)


def run():
    rng = np.random.default_rng(431175)
    sd = [3e-4, 7e-5]
    alpha = 0.4
    n, reps, nsrc = 2**20, 12, 13
    scores, _, groups = tables(sd)
    counts = np.zeros((2,2), int)
    wins = []
    for rep in range(reps):
        v = (2*rng.integers(2,size=(nsrc,n),dtype=np.int8)-1)
        src = tuple(rng.choice(nsrc, size=2, replace=False))
        y = store(rng.uniform(-.10, .10, n))
        for j in range(2):
            y = store(value(y) + sd[j]*(rng.standard_normal(n) + alpha*v[src[j]]))
        keep = groups[y] != 0
        g = groups[y[keep]]; z = scores[:, y[keep]].copy()
        shuf = np.empty_like(z)
        for k in np.unique(g):
            ix = np.flatnonzero(g == k); z[:,ix] -= z[:,ix].mean(1, keepdims=True)
            shuf[:,ix] = z[:,rng.permutation(ix)]
        per = []
        for arm, m in enumerate((z,shuf)):
            dot = v[:,keep].astype(np.float32) @ m.T
            top = np.argmax(dot, axis=0)
            counts[arm] += top == src
            per.append(top.tolist())
        wins.append(dict(true=list(map(int,src)), called=per[0], shuffle=per[1], scored=int(keep.sum())))
    return dict(seed=431175, coordinates_per_case=n, independent_cases=reps, candidates=nsrc, mean_shift_in_sd=alpha,
                sigmas=sd, hits_early_late=counts[0].tolist(), shuffle_hits_early_late=counts[1].tolist(), cases=wins)


if __name__ == '__main__':
    d = run(); dest = Path(__file__).resolve().parents[2] / 'results/SignedRound/planted.json'
    dest.write_text(json.dumps(d,indent=2)+'\n'); print(json.dumps({k:v for k,v in d.items() if k!='cases'}))
