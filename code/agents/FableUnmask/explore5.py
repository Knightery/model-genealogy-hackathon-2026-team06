import numpy as np, lib, feats
from lib import *
from harness import STUD, KEYS, report
import harness
np.set_printoptions(linewidth=220, precision=3, suppress=True)
D = Data('flat'); X = D.X(); Do = Data('flat', 'o_'); Xo = Do.X()
F = feats.feats(D); Fo = feats.feats(Do, 'other')
cidx = cell_index(D.src, D.cap)
OTH = sorted(set(Do.src)); oidx = cell_index(Do.src, Do.cap, OTH)
capd = lambda cap: np.stack([(cap == c) * 1.0 for c in CAPS], 1)
ST = [s for s in STUD if os.path.exists(f'{OUT}/grid/o_{s}.npz')]; harness.STUD = ST
def run(lam, cols, use_caps=True, quad=True, verbose=False):
    T1, T3 = {}, {}
    loso = []
    for s in ST:
        y, _ = D.span(s); yo, _ = Do.span(s)
        m = np.isfinite(X).all(1) & np.isfinite(y); mo = np.isfinite(Xo).all(1) & np.isfinite(yo)
        A = np.c_[np.ones(m.sum()), X[m]]; b = np.linalg.lstsq(A, y[m], rcond=None)[0]
        r = np.full(len(y), np.nan); r[m] = y[m] - A @ b
        ro = np.full(len(yo), np.nan); ro[mo] = yo[mo] - b[0] - Xo[mo] @ b[1:]
        def Z(Fm, Xm, cap):
            parts = [Fm[:, cols]]
            if quad: parts += [Xm.mean(1, keepdims=True), Xm.std(1, keepdims=True), Xm.mean(1, keepdims=True) ** 2]
            if use_caps: parts.append(capd(cap))
            return np.concatenate(parts, 1)
        Zt, Zo = Z(F, np.nan_to_num(X), D.cap), Z(Fo, np.nan_to_num(Xo), Do.cap)
        mu, sd = Zo[mo].mean(0), Zo[mo].std(0) + 1e-9
        Zt, Zo = (Zt - mu) / sd, (Zo - mu) / sd
        def ridge(Ztr, ytr):
            ym = ytr.mean(); w = np.linalg.solve(Ztr.T @ Ztr + lam * len(ytr) * np.eye(Ztr.shape[1]), Ztr.T @ (ytr - ym)); return ym, w
        ym, w = ridge(Zo[mo], ro[mo])
        g = ym + Zt @ w
        T1[s] = cell_mean(r, cidx, 32).reshape(4, 8); T3[s] = cell_mean(r - g, cidx, 32).reshape(4, 8)
        # leave-one-placebo-source-out check of the generic model
        pred = np.full(len(yo), np.nan)
        for o in OTH:
            tr = mo & (Do.src != o); te = mo & (Do.src == o)
            ym2, w2 = ridge(Zo[tr], ro[tr]); pred[te] = ym2 + Zo[te] @ w2
        a, p = cell_mean(ro, oidx, 20), cell_mean(pred, oidx, 20)
        loso.append((s, np.corrcoef(a, p)[0, 1], np.sqrt(np.mean(a ** 2)), np.sqrt(np.mean((a - p) ** 2))))
    print(f'lam {lam} ncols {len(cols)} caps {use_caps} quad {quad}: LOSO placebo cell corr/rms-before/rms-after ' + ' '.join(f'{s[:4]}:{c:.2f}/{b:.3f}/{a:.3f}' for s, c, b, a in loso))
    report('   T1 (v0)', T1); report('   T3 (v0 - placebo-trained generic)', T3, verbose=verbose)
    return T3
allc = list(range(len(feats.NAMES)))
for lam in [0.01, 0.1, 1.0]:
    run(lam, allc)
run(0.1, allc, use_caps=False)
run(0.1, allc, quad=False)
run(0.1, [0, 1, 2, 3, 4, 5, 6, 7, 8], verbose=True)
