"""Leave-one-student-out loss of the whole pipeline under option changes (public students only)."""
import sys, json, numpy as np, unmask, harness
from lib import *
from scipy.optimize import minimize
STUD = harness.STUD; KEYS = harness.KEYS
def run(tag, **opt):
    old = {k: getattr(unmask, k) for k in opt}
    for k, v in opt.items(): setattr(unmask, k, v)
    unmask._S.clear()
    F = {s: unmask.features(s) for s in STUD}
    def loss(th, S):
        c = dict(unmask.CONST, A=th[0], B=min(th[1], 2.0)); L = 0
        for s in S:
            p = unmask.prob(F[s], c); K = KEYS[s]
            L += 0.3 * ((p - K) ** 2).mean() + 0.5 * ((p.max(0) - K.max(0)) ** 2).mean()
        return L / len(S)
    def fit(S):
        return min((minimize(loss, x0, args=(S,), method='Nelder-Mead') for x0 in ([-3, 0.8], [-4, 1.0], [-5, 1.6])), key=lambda r: r.fun)
    b = fit(STUD); lo = [loss(fit([x for x in STUD if x != s]).x, [s]) for s in STUD]
    U = {s: F[s]['u'] for s in STUD}
    aucs = [auc(U[s], KEYS[s]) for s in STUD if KEYS[s].sum()]
    print(f'{tag:34s} A,B {b.x.round(2)} in {b.fun:.4f} LOSO {np.mean(lo):.4f} | AUC mean {np.mean(aucs):.3f} | ' + ' '.join(f'{s[:4]}:{v:.3f}' for s, v in zip(STUD, lo)), flush=True)
    for k, v in old.items(): setattr(unmask, k, v)
    unmask._S.clear()
if __name__ == '__main__':
    run('v3 defaults')
    for w in [0.0, 0.25, 0.75, 1.0]: run(f'SHRINK {w}', SHRINK=w)
    for l in [0.1, 10.0]: run(f'LAM {l}', LAM=l)
    run('CLIP 1', CLIP=1)
    for k in [0.35, 0.65]: run(f'KAPPA {k}', KAPPA=k)
