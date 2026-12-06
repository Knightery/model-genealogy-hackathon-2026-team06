"""Untouched test (WeightFable's request): pool P = rows of tokens frequent in teacher text (8 teachers pooled,
document frequency >= DFMIN), pool Q = rows of tokens absent from all teacher and outside text, matched to P one-to-one
on the file's own rownorm decile; Q2 = same but restricted to ids < 131072 (Apertus output vocabulary).
P and Q are each split into 8 eighths (rowpool.py) for half-sample uncertainty.
usage: apq.py build <tok> <par.npz> <pools_out.json>   |   apq.py fit <rp.npz>"""
import sys, json, numpy as np
sys.path.insert(0, '/home/ubuntu/studies/weight-genealogy-20261205/agents/RowKick')
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'WeightFable'))
import pools as PL
DFMIN = 30


def build(tok, par, out):
    rn = np.load(par)['rownorm']; R = len(rn)
    src, cap, ind, ptr, V, special = PL.presence(tok)
    nV = min(R, V + 4096)
    ok = np.ones(nV, bool); ok[[s for s in special if s < nV]] = False
    dt = PL.df_of(np.isin(src, PL.TEACH), ind, ptr, V)[:nV]; dall = PL.df_of(np.ones(len(src), bool), ind, ptr, V)[:nV]
    redges = np.quantile(rn[:nV][ok], np.linspace(0, 1, 11)[1:-1]); rdec = np.searchsorted(redges, rn[:nV], side='right')
    rng = np.random.default_rng(5)
    P = np.nonzero(ok & (dt >= DFMIN))[0]
    pools = {'P': P.tolist()}
    for nm, lim in (('Q', nV), ('Q2', 131072)):
        cand = np.nonzero(ok & (dall == 0) & (np.arange(nV) < lim))[0]; q = []
        for d in range(10):
            want = int((rdec[P] == d).sum()); c = cand[rdec[cand] == d]
            q += rng.choice(c, min(want, len(c)), replace=False).tolist()
        pools[nm] = q
    print(tok, {k: len(v) for k, v in pools.items()}, 'P rownorm', float(rn[P].mean()), 'Q', float(rn[pools['Q']].mean()), 'Q2', float(rn[pools['Q2']].mean()) if pools['Q2'] else None)
    json.dump(PL.eighths(pools), open(out, 'w'))


def fit(rp):
    import kick as K, fit3
    z = np.load(rp); names = [str(n) for n in z['names']]; H = z['hist']; idx = {n: i for i, n in enumerate(names)}
    rng = np.random.default_rng(3); halves = [rng.choice(8, 4, replace=False) for _ in range(8)]
    res = {}
    for b in ('P', 'Q', 'Q2'):
        if f'{b}#0' not in idx:
            continue
        e = np.stack([H[idx[f'{b}#{j}']].astype(np.int64) for j in range(8)])
        if e.sum() == 0:
            continue
        def st(h):
            r = fit3.fit_hist(K.fold(h))
            if r is None:
                return None
            sig = r[f"sig{r['order']}"] if r['order'] else []
            return dict(gain_dof=(r['rss0'] - r['rss1']) / r['dof'], order=r['order'], last_sd=sig[-1] if sig else 0.0,
                        sumsq=sum(s * s for s in sig), sig=sig, sig1=(r['sig1'] or [0.0])[0], dof=r['dof'])
        f = st(e.sum(0)); hs = [st(e[h].sum(0)) for h in halves]
        f['n_rows'] = int(z['n_rows'][idx[f'{b}#0']]) * 8
        f['se_gain_dof'] = float(np.std([h['gain_dof'] for h in hs if h]))
        f['se_sig1'] = float(np.std([h['sig1'] for h in hs if h]))
        res[b] = f
    return res


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build(*sys.argv[2:5])
    else:
        r = fit(sys.argv[2]); print(json.dumps(r, default=float))
