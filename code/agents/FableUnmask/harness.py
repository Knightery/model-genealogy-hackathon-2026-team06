import numpy as np, lib
from lib import *
np.set_printoptions(linewidth=220, precision=3, suppress=True)
STUD = [s for s in PUBLIC if os.path.exists(f'{OUT}/grid/{s}.npz')]
KEYS = {s: key(s) for s in STUD}

def report(name, tabs, cut=None, verbose=False):
    """tabs: student -> 4x8 score table (higher = keyed). Prints per-student AUC, hidden ranks, false cells."""
    line = f'{name:38s}'
    aucs = []
    pool_s, pool_l = [], []
    for s in STUD:
        K = KEYS[s]; T = tabs[s]
        if K.sum():
            a = auc(T, K); aucs.append(a); line += f' {s[:4]}:{a:.2f}'
        pool_s.append(T.ravel()); pool_l.append(K.ravel())
    ps, pl = np.concatenate(pool_s), np.concatenate(pool_l)
    line += f' | mean {np.mean(aucs):.2f} pooled {auc(ps, pl):.2f}'
    hid = ' '.join(f"{s[:4]}:{ranks(tabs[s], HIDDEN[s])}" for s in HIDDEN if s in tabs)
    line += ' | hid ' + hid
    # false cells on untouched at the cut that keeps half of hidden cells
    hv = np.concatenate([[tabs[s][CAPS.index(c), TEACHERS.index(t)] for t, c in HIDDEN[s]] for s in HIDDEN if s in tabs])
    c = np.median(hv) if cut is None else cut
    fp = {s: int((tabs[s] >= c).sum()) for s in ('1332fa', 'f1321c') if s in tabs}
    fpk = sum(int(((tabs[s] >= c) & (KEYS[s] == 0)).sum()) for s in STUD if KEYS[s].sum())
    tpk = sum(int(((tabs[s] >= c) & (KEYS[s] == 1)).sum()) for s in STUD if KEYS[s].sum())
    nk = sum(int(KEYS[s].sum()) for s in STUD)
    line += f' | cut {c:.3f}: untouched false {fp}, keyed students tp {tpk}/{nk} fp {fpk}'
    print(line, flush=True)
    if verbose:
        for s in STUD:
            print(s); print(show(tabs[s], KEYS[s], '{:6.2f}'))
    return np.mean(aucs)

def fit_resid(y, X, m, mode='ols', lam=1.0, cidx=None, prompt=None):
    """per-text residual of y on X (texts in mask m)."""
    res = np.full(len(y), np.nan)
    if mode == 'ols':
        A = np.c_[np.ones(m.sum()), X[m]]
        b = np.linalg.lstsq(A, y[m], rcond=None)[0]
        res[m] = y[m] - A @ b
    elif mode == 'ridge_cv':          # cross-fitted by prompt (5 folds), ridge lam on standardised X
        pr = np.unique(prompt[m]); rng = np.random.RandomState(0); f = rng.randint(0, 5, len(pr)); fold = dict(zip(pr, f))
        fo = np.array([fold.get(p, -1) for p in prompt])
        mu, sd = X[m].mean(0), X[m].std(0)
        Z = (X - mu) / sd
        for k in range(5):
            tr = m & (fo != k); te = m & (fo == k)
            A = Z[tr]; yy = y[tr]; ym = yy.mean()
            b = np.linalg.solve(A.T @ A + lam * len(yy) / 100 * np.eye(A.shape[1]), A.T @ (yy - ym))
            res[te] = y[te] - ym - Z[te] @ b
    elif mode == 'demean':            # weights from within-cell variation only; intercept = median residual
        yd = y.copy(); Xd = X.copy()
        for k in np.unique(cidx[m]):
            mm = m & (cidx == k)
            yd[mm] -= y[mm].mean(); Xd[mm] -= X[mm].mean(0)
        A = Xd[m]
        b = np.linalg.solve(A.T @ A + lam * 1e-3 * len(A) * np.eye(A.shape[1]) * A.var(), A.T @ yd[m])
        r = y - X @ b
        res[m] = r[m] - np.median(r[m])
    return res

def tables(D, X, a=0, b=None, mode='ols', stat='mean', **kw):
    cidx = cell_index(D.src, D.cap)
    out = {}
    for s in STUD:
        y, _ = D.span(s, a, b)
        m = np.isfinite(X).all(1) & np.isfinite(y)
        r = fit_resid(y, X, m, mode, cidx=cidx, prompt=D.prompt, **kw)
        if stat == 'mean':
            out[s] = cell_mean(r, cidx, 32).reshape(4, 8)
        else:
            t = np.full(32, np.nan)
            for k in range(32):
                v = r[(cidx == k) & np.isfinite(r)]
                if len(v) > 5: t[k] = v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))
            out[s] = t.reshape(4, 8)
    return out

if __name__ == '__main__':
    for variant in ['flat', 'c']:
        D = Data(variant)
        print('==', variant, 'students', STUD)
        X = D.X()
        for mode in ['ols', 'ridge_cv', 'demean']:
            for stat in ['mean', 't']:
                report(f'{variant} full {mode} {stat}', tables(D, X, mode=mode, stat=stat), verbose=(mode == 'ols' and stat == 'mean' and variant == 'flat'))
        for (a, b) in [(0, 64), (0, 128), (64, 192), (64, 256), (128, 512), (192, 448), (256, 1024), (448, 960), (512, None), (960, None), (64, None), (128, None)]:
            Xb = D.X(a, b)
            for stat in ['mean', 't']:
                report(f'{variant} [{a},{b}) ols {stat}', tables(D, Xb, a, b, 'ols', stat))
