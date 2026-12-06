"""Steps 3-4 for histogram families (gpt-oss, Gemma): fit3.fit_hist on each pool's folded bf16 histogram.
usage: hist_an.py <rp_<id6>.npz> <out.json> <null_out.json>
Stats per pool: G = rss0 - rss1 (single-kick gain), msq1 = sig1^2 (best single kick, always fitted), msqk = sum of
sig^2 of the accepted kicks.  Contrast = marker - matched control.  Uncertainty: 8 random halves (4 of the 8
disjoint eighths) of marker and control each; G of a half doubled; se = sd of half contrasts."""
import sys, json, numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), '..', 'WeightFable'))
import kick as K, fit3
STATS = ('G', 'msq1', 'msqk', 's1')


def stats(h, scale=1.0):
    r = fit3.fit_hist(K.fold(h))
    if r is None:
        return None
    return dict(G=scale * (r['rss0'] - r['rss1']), msq1=1e10 * (r['sig1'] or [0.0])[0] ** 2,
                msqk=1e10 * sum(s * s for s in r[f"sig{r['order']}"]) if r['order'] else 0.0, order=r['order'], sig1=(r['sig1'] or [0.0])[0], s1=1e5 * (r['sig1'] or [0.0])[0])


def main(rp, out, nout):
    z = np.load(rp); names = [str(n) for n in z['names']]; H = z['hist']
    idx = {n: i for i, n in enumerate(names)}
    base = sorted({n.rsplit('#', 1)[0] for n in names})
    rng = np.random.default_rng(3); halves = [rng.choice(8, 4, replace=False) for _ in range(8)]
    S = {}
    for b in base:
        e = np.stack([H[idx[f'{b}#{j}']].astype(np.int64) for j in range(8)])
        S[b] = dict(full=stats(e.sum(0)), halves=[stats(e[hh].sum(0), 2.0) for hh in halves], n=None)
    res = {'pools': {}}; nul = []
    for b in base:
        if b.split('|')[0].startswith('perm') and '|ctl|' in b or b.startswith('ctl|'):
            continue
        f = S[b]['full']; r = dict(f or {})
        c = 'ctl|' + b if not b.startswith('perm') else b.replace('|cap|', '|ctl|cap|')
        if c in S and f and S[c]['full']:
            for k in STATS:
                con = f[k] - S[c]['full'][k]
                hs = [a[k] - d[k] for a, d in zip(S[b]['halves'], S[c]['halves']) if a and d]
                se = float(np.std(hs)) if len(hs) > 2 else float('nan')
                r[f'con{k}'] = con; r[f'se{k}'] = se; r[f'z{k}'] = con / se if se > 0 else float('nan')
        if b.startswith('perm'):
            nul.append(dict(pool=b, **r))
        else:
            res['pools'][b] = r
    json.dump(res, open(out, 'w'), indent=0); json.dump(nul, open(nout, 'w'))


if __name__ == '__main__':
    main(*sys.argv[1:4])
