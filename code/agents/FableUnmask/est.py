"""Estimator family for FableUnmask: per-text synthetic control from the reference panel, cell statistics,
pseudo-student (leave-one-reference-out) null.  Each student is processed alone."""
import numpy as np, lib, os
from lib import *

class Panel:
    """Reference panel on teacher texts (and placebo texts when present) for one variant / clip level."""
    def __init__(self, variant='flat', clip=0, ref_names=None, a=0, b=None, tw=()):
        self.D = Data(variant, '', ref_names, clip)
        self.X = self.D.X(a, b); self.a, self.b = a, b
        self.tw = [self.D.span('tw_' + t, a, b)[0] for t in tw]          # teacher real-weight nuisance columns
        self.cidx = cell_index(self.D.src, self.D.cap)
        try:
            self.Do = Data(variant, 'o_', self.D.refs, clip); self.Xo = self.Do.X(a, b)
            self.oth = sorted(set(self.Do.src)); self.oidx = cell_index(self.Do.src, self.Do.cap, self.oth)
        except Exception:
            self.Do = None
        self._null = {}

    def y(self, name, placebo=False):
        D = self.Do if placebo else self.D
        return D.span(name, self.a, self.b)[0]

    def resid(self, y, X, mode='ols', centre=True, lam=1.0):
        lam = getattr(self, 'lam', lam)
        """per-text residual of the student on the panel; optional per-prompt centring over the 8 teachers."""
        D = self.D
        Z = np.c_[X] if not self.tw else np.c_[X, np.stack(self.tw, 1)]
        m = np.isfinite(Z).all(1) & np.isfinite(y)
        r = np.full(len(y), np.nan)
        if mode == 'ols':
            A = np.c_[np.ones(m.sum()), Z[m]]
            coef = np.linalg.lstsq(A, y[m], rcond=None)[0]
            r[m] = y[m] - A @ coef
        elif mode == 'ridge':           # cross-fitted by prompt
            pr = np.unique(D.prompt[m]); rng = np.random.RandomState(0); fold = dict(zip(pr, rng.randint(0, 5, len(pr))))
            fo = np.array([fold.get(p, -1) for p in D.prompt])
            mu, sd = Z[m].mean(0), Z[m].std(0); Zs = (Z - mu) / sd
            coef = None
            for k in range(5):
                tr, te = m & (fo != k), m & (fo == k)
                ym = y[tr].mean()
                w = np.linalg.solve(Zs[tr].T @ Zs[tr] + lam * tr.sum() / 100 * np.eye(Zs.shape[1]), Zs[tr].T @ (y[tr] - ym))
                r[te] = y[te] - ym - Zs[te] @ w
        elif mode == 'loto':            # leave-one-teacher-out: weights for teacher t's texts never see t's texts
            lam_ = lam
            for t in TEACHERS:
                te = m & (D.src == t); tr = m & (D.src != t)
                mu, sd = Z[tr].mean(0), Z[tr].std(0); Zs = (Z - mu) / sd
                ym = y[tr].mean()
                w = np.linalg.solve(Zs[tr].T @ Zs[tr] + lam_ * tr.sum() / 100 * np.eye(Zs.shape[1]), Zs[tr].T @ (y[tr] - ym))
                r[te] = y[te] - ym - Zs[te] @ w
            coef = None
        elif mode.startswith('pca'):    # low-rank factor model: text factors of the panel, student projected in
            k = int(mode[3:]); mu, sd = Z[m].mean(0), Z[m].std(0); Zs = (Z - mu) / sd
            U, S, Vt = np.linalg.svd(Zs[m], full_matrices=False)
            Fk = Zs @ Vt[:k].T
            A = np.c_[np.ones(m.sum()), Fk[m]]; coef = np.linalg.lstsq(A, y[m], rcond=None)[0]
            r[m] = y[m] - A @ coef
        elif mode == 'demean':          # weights from within-cell variation only (no treatment leakage)
            yd, Zd = y.copy(), Z.copy()
            for k in np.unique(self.cidx[m]):
                mm = m & (self.cidx == k); yd[mm] -= y[mm].mean(); Zd[mm] -= Z[mm].mean(0)
            w = np.linalg.lstsq(Zd[m], yd[m], rcond=None)[0]
            r[m] = y[m] - Z[m] @ w; r[m] -= np.median(r[m]); coef = np.r_[0, w]
        if centre:
            pm = {}
            for p in np.unique(D.prompt[m]):
                mm = m & (D.prompt == p); pm[p] = r[mm].mean()
            r = r - np.array([pm.get(p, np.nan) for p in D.prompt])
        return r, coef

    def table(self, name, mode='ols', centre=True, stat='mean', drop=None):
        """4x8 cell table for model `name` (student id6 or 'ref_x'); drop = reference index to leave out."""
        y = self.y(name)
        X = self.X if drop is None else np.delete(self.X, drop, 1)
        r, coef = self.resid(y, X, mode, centre)
        if stat == 'mean':
            return cell_mean(r, self.cidx, 32).reshape(4, 8)
        t = np.full(32, np.nan)
        for k in range(32):
            v = r[(self.cidx == k) & np.isfinite(r)]
            if len(v) > 5: t[k] = v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))
        return t.reshape(4, 8)

    def null(self, mode='ols', centre=True, stat='mean'):
        """pseudo-students: every reference scored against the others -> (n_ref, 4, 8)."""
        k = (mode, centre, stat)
        if k not in self._null:
            # same-family siblings (names 'sib_*') serve as regressors only, never as pseudo-students
            self._null[k] = np.stack([self.table('ref_' + r, mode, centre, stat, drop=j) for j, r in enumerate(self.D.refs)
                                      if not r.startswith('sib_')])
        return self._null[k]

    def z(self, name, mode='ols', centre=True, stat='mean', pool='cell'):
        """cell statistic standardised by the pseudo-student null (sd per cell, shrunk to the pooled sd)."""
        T = self.table(name, mode, centre, stat); N = self.null(mode, centre, stat)
        sd_cell = np.sqrt((N ** 2).mean(0)); sd_all = np.sqrt((N ** 2).mean())
        sd = {'cell': np.sqrt(0.5 * sd_cell ** 2 + 0.5 * sd_all ** 2), 'all': sd_all + 0 * sd_cell}[pool]
        return T / sd


def placebo_table(Pn, name, centre=True, lam=1.0, drop=None):
    """(4 x n_other) residual cell means of the never-trained outside sources: weights fitted on all teacher texts
    (ridge on the panel only), same per-prompt centring as the teacher cells.  None without a placebo file."""
    tagged = name if name.startswith('ref_') else name
    if Pn.Do is None or not os.path.exists(f'{OUT}/{Pn.D.gdir}/o_{tagged}.npz'):
        return None
    D, Do = Pn.D, Pn.Do
    y, yo = Pn.y(name), Pn.y(name, placebo=True)
    Z, Zo_ = (Pn.X, Pn.Xo) if drop is None else (np.delete(Pn.X, drop, 1), np.delete(Pn.Xo, drop, 1))
    m = np.isfinite(Z).all(1) & np.isfinite(y); mo = np.isfinite(Zo_).all(1) & np.isfinite(yo)
    mu, sd = Z[m].mean(0), Z[m].std(0); Zs = (Z - mu) / sd; Zo = (Zo_ - mu) / sd
    ym = y[m].mean()
    w = np.linalg.solve(Zs[m].T @ Zs[m] + lam * m.sum() / 100 * np.eye(Zs.shape[1]), Zs[m].T @ (y[m] - ym))
    r = np.full(len(y), np.nan); r[m] = y[m] - ym - Zs[m] @ w
    ro = np.full(len(yo), np.nan); ro[mo] = yo[mo] - ym - Zo[mo] @ w
    if centre:
        pm = {p: r[m & (D.prompt == p)].mean() for p in np.unique(D.prompt[m])}
        ro = ro - np.array([pm.get(p, np.nan) for p in Do.prompt])
    return cell_mean(ro, Pn.oidx, 4 * len(Pn.oth)).reshape(4, len(Pn.oth))
