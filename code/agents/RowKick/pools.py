"""Step 2: marker pools, matched controls, frequency-decile pools, absent pool for one tokenizer.
usage: pools.py <tok> <out.json> [rows] [par.npz for rownorm matching (Llama)] [--eighths]
Cell markers (source s, cap c; 8 teachers + 5 outside models): smoothed log-odds z of document frequency in (s, c)
against the other 12 sources of the same capability.  Capability markers: teacher docs of cap c against teacher docs
of the other three capabilities.  Controls: tokens that are no marker of any pool, matched one-to-one on pooled
document-frequency decile (and rownorm decile if par given), nearest log df inside the bin."""
import sys, json, numpy as np
P = '/home/ubuntu/studies/weight-genealogy-20261205'
TEACH = ['large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron']
CAPS = ['reasoning', 'math', 'IF', 'agentic']
OUTV = {'a9': 131072}
N_CELL, N_CAP, MIN_D_CELL, MIN_D_CAP, ZMIN = 500, 1000, 4, 10, 2.5
CAP_ZMIN = ZMIN          # histogram families with big capability pools lower this (pools_hist.py --big)


def presence(tok):
    z = np.load(f'{P}/results/RowKick/prof_{tok}.npz')
    src, cap, ind, ptr, V = z['docsrc'], z['doccap'], z['ind'], z['ptr'], int(z['vocab'])
    return src, cap, ind, ptr, V, set(z['special'].tolist())


def df_of(sel, ind, ptr, V):
    d = np.zeros(V + 4096, np.int64)
    for i in np.nonzero(sel)[0]:
        d[ind[ptr[i]:ptr[i + 1]]] += 1
    return d


def logodds_z(d1, n1, d0, n0, a=0.5, neutral=False):
    lo = np.log((d1 + a) / (n1 - d1 + a)) - np.log((d0 + a) / (n0 - d0 + a))
    z = lo / np.sqrt(1 / (d1 + a) + 1 / (n1 - d1 + a) + 1 / (d0 + a) + 1 / (n0 - d0 + a))
    return ((np.abs(z) < 1) | (np.abs(lo) < 0.4)) if neutral else z


def build(tok, R, rownorm=None, seed=0, cap_override=None):
    src, cap, ind, ptr, V, special = presence(tok)
    if cap_override is not None:
        cap = cap_override
    nV = min(R, OUTV.get(tok, R), V + 4096)
    ok = np.ones(nV, bool); ok[[s for s in special if s < nV]] = False
    sources = TEACH + sorted(set(src) - set(TEACH))
    D = {(s, c): df_of((src == s) & (cap == c), ind, ptr, V)[:nV] for s in sources for c in CAPS}
    N = {(s, c): int(((src == s) & (cap == c)).sum()) for s in sources for c in CAPS}
    pools, meta, zs, mdf = {}, {}, {}, {}
    dall = sum(D.values())
    for c in CAPS:
        dc = sum(D[s, c] for s in sources); nc = sum(N[s, c] for s in sources)
        for s in sources:
            z = logodds_z(D[s, c], N[s, c], dc - D[s, c], nc - N[s, c])
            nm = f'cell|{c}|{s}'; zs[nm] = logodds_z(D[s, c], N[s, c], dc - D[s, c], nc - N[s, c], neutral=True); mdf[nm] = dc
            z[~ok | (D[s, c] < MIN_D_CELL)] = -np.inf
            top = np.argsort(-z)[:N_CELL]; top = top[np.isfinite(z[top]) & ((z[top] > ZMIN) | ((np.arange(len(top)) < 300) & (z[top] > 1)))]
            pools[nm] = top.tolist(); meta[nm] = dict(zmin=float(z[top].min()) if len(top) else None, n=len(top))
    for c in CAPS:
        d1 = sum(D[s, c] for s in TEACH); n1 = sum(N[s, c] for s in TEACH)
        d0 = sum(D[s, x] for s in TEACH for x in CAPS if x != c); n0 = sum(N[s, x] for s in TEACH for x in CAPS if x != c)
        z = logodds_z(d1, n1, d0, n0)
        nm = f'cap|{c}'; zs[nm] = logodds_z(d1, n1, d0, n0, neutral=True); mdf[nm] = dall
        z[~ok | (d1 < MIN_D_CAP)] = -np.inf
        top = np.argsort(-z)[:N_CAP]; top = top[np.isfinite(z[top]) & (z[top] > CAP_ZMIN)]
        pools[nm] = top.tolist(); meta[nm] = dict(zmin=float(z[top].min()), n=len(top))
    marker = np.zeros(nV, bool)
    for v in pools.values():
        marker[v] = True
    seen = ok & (dall > 0)
    rng = np.random.default_rng(seed)
    sid = np.nonzero(seen)[0]; order = sid[np.lexsort((rng.random(len(sid)), dall[sid]))]
    fdec = np.full(nV, -1); fdec[order] = np.arange(len(order)) * 10 // len(order)
    rdec = np.zeros(nV, int)
    if rownorm is not None:
        rn = rownorm[:nV]; redges = np.quantile(rn[ok], np.linspace(0, 1, 11)[1:-1]); rdec = np.searchsorted(redges, rn, side='right')
    for nm in list(pools):
        # control: tokens neutral for this pool (|z| < 1), matched one-to-one on nearest log document frequency
        # (capability df for cell pools, pooled df for capability pools) inside the same rownorm decile
        ldf = np.log(np.maximum(mdf[nm], 1)); cand = np.nonzero(seen & zs[nm])[0]
        free = np.ones(len(cand), bool); ctl = []
        for t in rng.permutation(pools[nm]):
            ii = np.nonzero(free & (rdec[cand] == rdec[t]))[0]
            if len(ii) == 0:
                continue
            dd = np.abs(ldf[cand[ii]] - ldf[t]); best = ii[dd <= dd.min() + 1e-9]
            j = int(rng.choice(best)); free[j] = False; ctl.append(int(cand[j]))
        pools['ctl|' + nm] = ctl
        meta[nm].update(mean_ldf=float(ldf[pools[nm]].mean()) if pools[nm] else None, ctl_mean_ldf=float(ldf[ctl].mean()) if ctl else None, nctl=len(ctl))
    for q in range(10):
        ids = np.nonzero(seen & (fdec == q))[0]
        pools[f'dec|{q}'] = sorted(rng.choice(ids, min(1000, len(ids)), replace=False).tolist())
        meta[f'dec|{q}'] = dict(n=len(ids), df_lo=int(dall[ids].min()), df_hi=int(dall[ids].max()))
    l2 = np.floor(np.log2(np.maximum(dall, 1))).astype(int)
    for b in range(int(l2[seen].max()) + 1):
        ids = np.nonzero(seen & (l2 == b))[0]
        if len(ids) >= 30:
            pools[f'l2df|{b}'] = sorted(rng.choice(ids, min(1000, len(ids)), replace=False).tolist())
            meta[f'l2df|{b}'] = dict(n=len(ids), df_lo=int(dall[ids].min()), df_hi=int(dall[ids].max()))
    ab = np.nonzero(ok & (dall == 0))[0]
    pools['absent'] = sorted(rng.choice(ab, min(1000, len(ab)), replace=False).tolist()); meta['absent'] = dict(n=len(ab))
    return pools, meta, dict(dall=dall, fdec=fdec, ok=ok, marker=marker, sources=sources, nV=nV, mdf=mdf, neutral=zs)


def eighths(pools, seed=1):
    rng = np.random.default_rng(seed); out = {}
    for nm, ids in pools.items():
        p = rng.permutation(ids)
        for e in range(8):
            out[f'{nm}#{e}'] = sorted(int(x) for x in p[e::8])
    return out


if __name__ == '__main__':
    tok, out, R = sys.argv[1], sys.argv[2], int(sys.argv[3])
    rn = np.load(sys.argv[4])['rownorm'] if len(sys.argv) > 4 and sys.argv[4].endswith('.npz') else None
    pools, meta, _ = build(tok, R, rn)
    json.dump(eighths(pools) if '--eighths' in sys.argv else pools, open(out, 'w'))
    json.dump(meta, open(out.replace('.json', '_meta.json'), 'w'), indent=0)
    for k, v in meta.items():
        if k.startswith('cap') or k.startswith('dec') or k == 'absent' or k.endswith('|beam'):
            print(k, v)
