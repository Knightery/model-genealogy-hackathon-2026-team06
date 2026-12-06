"""Per-tensor fit of 0-3 successive Gaussian kicks (binade-boundary re-rounding model) to ONE checkpoint.
usage: fit3.py <hist_dir> <out_dir> <id6> [...]  -> <out_dir>/kick3_<id6>.json
Sigma grid quarter-octave with parabolic refinement; nuisance cubic log-density per boundary."""
import sys, os, re, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kick as K

KS = list(range(-11, -1))
SI = np.arange(-20, 13)              # s = 2^(i/4): 0.031 .. 8 (units of the spacing above the boundary)
NJ = 48
SIG = 2.0 ** (np.arange(NJ) / 4.0 - 20)   # 9.5e-7 .. 3.3e-3
MINC = 40
PEN = 30.0                           # RSS gain required per extra kick
_tab = None
A_ = np.vander(K.T_ / 12.0, 4, increasing=True)


def table():
    global _tab
    if _tab is None:
        n = len(SI) + 1
        ker = [None] + [K.kernel(2.0 ** (i / 4.0)) for i in SI]
        sl = slice(K.NF - K.W_F, K.NF + K.W_C)
        T = np.zeros((n, n, n, K.W_F + K.W_C))
        for a in range(n):
            ma = K.WID if ker[a] is None else ker[a] @ K.WID
            for b in range(n):
                mb = ma if ker[b] is None else ker[b] @ ma
                for c in range(n):
                    m = mb if ker[c] is None else ker[c] @ mb
                    T[a, b, c] = np.log(m[sl] / K.WID[sl])
        _tab = T.reshape(-1, T.shape[-1])
    return _tab


def s_index(k):
    i = np.arange(NJ) - 4 * (13 + k)
    e = np.clip(i, SI[0] - 1, SI[-1]) - SI[0] + 1
    return np.concatenate([[0], e])


def refine(tot, idx):
    """parabolic vertex in log2 sigma along each non-empty axis."""
    out = []
    for ax, j in enumerate(idx):
        if j == 0:
            continue
        lg = (j - 1) / 4.0 - 20
        if 1 < j < tot.shape[ax] - 1:
            lo = list(idx); hi = list(idx); lo[ax] = j - 1; hi[ax] = j + 1
            f0, f1, f2 = tot[tuple(lo)], tot[tuple(idx)], tot[tuple(hi)]
            den = f0 - 2 * f1 + f2
            if den > 0:
                lg += 0.25 * float(np.clip(0.5 * (f0 - f2) / den, -0.5, 0.5))
        out.append(2.0 ** lg)
    return out


def fit_hist(F):
    L = table(); n = NJ + 1; ns = len(SI) + 1
    tot = np.zeros((n, n, n)); used = []; npts = 0
    for k in KS:
        y = K.window(F, k)
        if y.min() < MINC:
            continue
        z0 = np.log(y / K.WW)
        WA = A_ * y[:, None]
        M = np.diag(y) - WA @ np.linalg.solve(A_.T @ WA, WA.T)
        Mz = M @ z0
        rss = float(z0 @ Mz) - 2 * (L @ Mz) + ((L @ M) * L).sum(1)
        ix = s_index(k)
        tot += rss.reshape(ns, ns, ns)[np.ix_(ix, ix, ix)]
        used.append(k); npts += len(y) - 4
    if not used:
        return None
    r = dict(dof=npts, ks=used, rss0=float(tot[0, 0, 0]))
    j1 = (0, 0, int(np.argmin(tot[0, 0, :])))
    b2 = np.unravel_index(int(np.argmin(tot[0])), tot[0].shape); j2 = (0, int(b2[0]), int(b2[1]))
    j3 = tuple(int(v) for v in np.unravel_index(int(np.argmin(tot)), tot.shape))
    for q, j in ((1, j1), (2, j2), (3, j3)):
        r[f'rss{q}'] = float(tot[j]); r[f'sig{q}'] = refine(tot, j)
    q = 0
    for nxt in (1, 2, 3):
        if r[f'rss{nxt - 1}'] - r[f'rss{nxt}'] > PEN and len(r[f'sig{nxt}']) == nxt:
            q = nxt
        else:
            break
    r['order'] = q
    return r


def layer_of(n):
    m = re.search(r'layers\.(\d+)\.', n)
    return int(m.group(1)) if m else -1


def kind_of(n):
    m = re.search(r'layers\.\d+\.(.*)', n)
    return m.group(1) if m else n


if __name__ == '__main__':
    hdir, odir = sys.argv[1], sys.argv[2]
    for i in sys.argv[3:]:
        t0 = time.time()
        names, shapes, H = K.load(f'{hdir}/hist_{i}.npz')
        rows = []
        for j, (nm, sh) in enumerate(zip(names, shapes)):
            if len(sh) < 2 or np.prod(sh) < 1e6:
                continue
            r = fit_hist(K.fold(H[j]))
            if r is None:
                continue
            r.update(name=nm, n=int(np.prod(sh)), layer=layer_of(nm), kind=kind_of(nm))
            rows.append(r)
        json.dump(rows, open(f'{odir}/kick3_{i}.json', 'w'))
        Lr = [r for r in rows if r['layer'] >= 0]
        od = np.bincount([r['order'] for r in Lr], minlength=4)
        print(i, len(Lr), 'orders', od.tolist(), 'rss/dof', [round(sum(r[f'rss{q}'] for r in Lr) / sum(r['dof'] for r in Lr), 2) for q in range(4)],
              'med sig3', [float(f'{v:.3g}') for v in np.median([r['sig3'] + [0] * (3 - len(r['sig3'])) for r in Lr], 0)], f'{time.time() - t0:.0f}s', flush=True)
