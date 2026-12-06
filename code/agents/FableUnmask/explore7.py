import numpy as np, lib
from lib import *
from harness import STUD, KEYS, report
import harness
np.set_printoptions(linewidth=250, precision=2, suppress=True)
D = Data('flat'); X = D.X(); Do = Data('flat', 'o_'); Xo = Do.X()
Z = np.load(f'{OUT}/stylelm_flat.npz'); Lt, Lo = Z['L_t'], Z['L_o']; SRC = list(Z['sources'])
cidx = cell_index(D.src, D.cap)
ST = [s for s in STUD if os.path.exists(f'{OUT}/grid/o_{s}.npz')]; harness.STUD = ST
capd = lambda cap: np.stack([(cap == c) * 1.0 for c in CAPS], 1)
def run(lam=0.0, fit_on='all', sm=True):
    Tc = {}; print(f'--- lam {lam} fit_on {fit_on}')
    print('student  teacher-level coef t-values:', ' '.join(f'{s[:6]:>6}' for s in SRC))
    tl = {}
    for s in ST:
        y, _ = D.span(s); yo, _ = Do.span(s)
        m = np.isfinite(X).all(1) & np.isfinite(y); mo = np.isfinite(Xo).all(1) & np.isfinite(yo)
        A = np.c_[np.ones(m.sum()), X[m]]; b = np.linalg.lstsq(A, y[m], rcond=None)[0]
        r = np.r_[y[m] - A @ b, yo[mo] - b[0] - Xo[mo] @ b[1:]]
        L = np.r_[Lt[m], Lo[mo]]; cap = np.r_[D.cap[m], Do.cap[mo]]
        if sm: L = np.exp(L) / np.exp(L).sum(1, keepdims=True)      # soft style posterior per text
        B = np.c_[capd(cap), L]
        G = B.T @ B + (lam + 1e-4) * np.eye(B.shape[1]); co = np.linalg.solve(G, B.T @ r)
        res = r - B @ co; cov = np.linalg.inv(G) * res.var()
        t = co / np.sqrt(np.diag(cov))
        K = KEYS[s]
        print(f'{s}  ', ' '.join(f'{v:6.1f}' + ('*' if j < 8 and K[:, j].any() else ' ') for j, v in enumerate(t[4:])))
        tl[s] = co[4:]
        # per-cap coefficients
        T = np.zeros((4, 13))
        for ci, c in enumerate(CAPS):
            mm = cap == c; Bc = np.c_[np.ones(mm.sum()), L[mm]]
            cc = np.linalg.solve(Bc.T @ Bc + (lam + 1e-4) * np.eye(14), Bc.T @ r[mm])
            T[ci] = cc[1:]
        # z against the placebo coefficients of the same capability
        pm, ps = T[:, 8:].mean(1, keepdims=True), T[:, 8:].std(1, ddof=1, keepdims=True)
        Tc[s] = (T[:, :8] - pm) / ps
    report('  style-regression cell z (placebo null)', Tc, verbose=False)
    # teacher-level AUC
    ts = np.concatenate([(tl[s][:8] - tl[s][8:].mean()) / tl[s][8:].std(ddof=1) for s in ST if KEYS[s].sum()])
    tk = np.concatenate([KEYS[s].any(0) for s in ST if KEYS[s].sum()])
    print('  teacher-level pooled AUC (z vs placebo coefs)', round(auc(ts, tk), 3))
    return Tc
run(0.0); run(0.0, sm=False); T = run(1.0)
for s in ST: print(s); print(show(T[s], KEYS[s]))
