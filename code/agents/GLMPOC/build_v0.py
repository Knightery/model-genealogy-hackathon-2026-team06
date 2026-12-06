"""Clean baseline v0: stage-wise style deltas only (student samples vs parent samples, TF-IDF style classifier
trained on teacher API text). No answer keys, no private-score feedback. Cells accumulate along the release chain."""
import json, sys
import numpy as np
from common import *
import score as sc

def build(tau=0.25, p_hit=1.0, flood='all'):
    S = style(); bases = {'1332fa', 'f1321c', 'de732c', 'gptoss20b', 'llama31_70b'}
    def vec(ck, c):
        if ck in S: return np.array([S[ck][c].get(t, 0) for t in TEACHERS])
        return np.zeros(8) if ck in bases else None
    st = stages(); parent = {c: p for _, p, c in st}; calls = {}; missing = []
    for fam, p, c in st:
        if any(vec(x, 'math') is None for x in (p, c)):
            missing.append((p, c)); calls[c] = None; continue
        D = np.array([vec(c, cap) - vec(p, cap) for cap in CAPS])
        cells = {}
        for j, t in enumerate(TEACHERS):
            if D[:, j].max() >= tau:
                hit = [i for i in range(4) if D[i, j] >= tau]
                for i in hit: cells[(CAPS[i], t)] = p_hit
        calls[c] = cells
    full = {s[8:14]: s for s in sc.roster()}
    sub = {}
    for short, sid in full.items():
        cells = {}; x = short
        while x in parent:
            for k, v in (calls.get(x) or {}).items(): cells[k] = max(cells.get(k, 0), v)
            x = parent[x]
        e = {}
        for (cap, t), v in cells.items(): e.setdefault(cap, {})[t] = v
        sub[sid] = e
    return sub, calls, missing

if __name__ == '__main__':
    for tau in (0.15, 0.2, 0.25, 0.3, 0.4):
        sub, calls, missing = build(tau)
        r = sc.score(sub); k = sc.cell_counts(sub)
        print(f"tau={tau}: public {r['public']:.2f} private {r['private']:.2f} | priv by fam {r['private_by_family']} | pub by fam {r['public_by_family']} | {k}")
    sub, calls, missing = build(0.25)
    print('stages without samples:', missing)
    json.dump(sub, open(f'{P}/results/GLMPOC/sub_v0_style.json', 'w'), indent=1)
