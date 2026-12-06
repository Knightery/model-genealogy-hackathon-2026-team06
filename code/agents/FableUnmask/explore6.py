import numpy as np, lib, feats, itertools
from lib import *
from harness import STUD, KEYS, report
import harness
np.set_printoptions(linewidth=250, precision=2, suppress=True)
D = Data('flat'); X = D.X(); Do = Data('flat', 'o_'); Xo = Do.X()
F = feats.feats(D); Fo = feats.feats(Do, 'other')
cidx = cell_index(D.src, D.cap)
OTH = sorted(set(Do.src)); oidx = cell_index(Do.src, Do.cap, OTH)
ST = [s for s in STUD if os.path.exists(f'{OUT}/grid/o_{s}.npz')]; harness.STUD = ST
# source-level feature means
print('feature means by source'); print('          ', ' '.join(f'{n[:6]:>6}' for n in feats.NAMES))
for t in TEACHERS: print(f'{t[:9]:10}', ' '.join(f'{v:6.2f}' for v in F[D.src == t].mean(0)))
for o in OTH: print(f'{o[:9]:10}', ' '.join(f'{v:6.2f}' for v in Fo[Do.src == o].mean(0)))
R = {}
for s in ST:
    y, _ = D.span(s); yo, _ = Do.span(s)
    m = np.isfinite(X).all(1) & np.isfinite(y); mo = np.isfinite(Xo).all(1) & np.isfinite(yo)
    A = np.c_[np.ones(m.sum()), X[m]]; b = np.linalg.lstsq(A, y[m], rcond=None)[0]
    r = np.full(len(y), np.nan); r[m] = y[m] - A @ b
    ro = np.full(len(yo), np.nan); ro[mo] = yo[mo] - b[0] - Xo[mo] @ b[1:]
    R[s] = (r, ro, m, mo)
def run(cols, lam=0.05, quiet=False, verbose=False):
    T3 = {}; loso = []; W = []
    for s in ST:
        r, ro, m, mo = R[s]
        Zt, Zo = F[:, cols], Fo[:, cols]
        mu, sd = Zo[mo].mean(0), Zo[mo].std(0) + 1e-9
        Zt, Zo = (Zt - mu) / sd, (Zo - mu) / sd
        def ridge(Ztr, ytr):
            ym = ytr.mean(); w = np.linalg.solve(Ztr.T @ Ztr + lam * len(ytr) * np.eye(Ztr.shape[1]), Ztr.T @ (ytr - ym)); return ym, w
        ym, w = ridge(Zo[mo], ro[mo]); W.append(w)
        T3[s] = cell_mean(r - ym - Zt @ w, cidx, 32).reshape(4, 8)
        pred = np.full(len(ro), np.nan)
        for o in OTH:
            tr = mo & (Do.src != o); te = mo & (Do.src == o)
            ym2, w2 = ridge(Zo[tr], ro[tr]); pred[te] = ym2 + Zo[te] @ w2
        a, p = cell_mean(ro, oidx, 20), cell_mean(pred, oidx, 20)
        loso.append(1 - np.mean((a - p) ** 2) / np.mean((a - a.mean()) ** 2))
    name = '+'.join(feats.NAMES[c] for c in cols)
    if not quiet:
        print(f'{name}: LOSO placebo-cell R2 ' + ' '.join(f'{s[:4]}:{v:.2f}' for s, v in zip(ST, loso)))
        print('   weights (x100) by student:'); print(np.array(W) * 100)
    return report(f'   T3 {name[:30]}', T3, verbose=verbose), np.mean([l for s, l in zip(ST, loso) if KEYS[s].sum()])
for c in range(len(feats.NAMES)):
    run([c], quiet=True)
run([1]); run([0, 1]); run([1, 15]); run([0, 1, 15]); run([0, 1, 2, 5, 6]); run([0, 1, 2, 3, 4, 5, 6, 15])
