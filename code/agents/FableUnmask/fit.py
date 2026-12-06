"""Fit the 4 global constants of unmask.prob on the PUBLIC students; leave-one-student-out check; write const.json."""
import json, numpy as np, unmask, harness
from lib import *
from scipy.optimize import minimize
STUD = harness.STUD; KEYS = harness.KEYS
F = {s: unmask.features(s) for s in STUD}
print('placebo available', {s: F[s]['has_placebo'] for s in STUD})
print('rms_z1', {s: round(F[s]['rms_z1'], 2) for s in STUD})
harness.report('u (final cell z)', {s: F[s]['u'] for s in STUD}, verbose=True)
harness.report('z1', {s: F[s]['z1'] for s in STUD}); harness.report('z2', {s: F[s]['z2'] for s in STUD})
BMAX = 2.0     # slope cap: the public cells are nearly separable, an uncapped fit turns into a hard threshold
def loss(th, S):
    c = dict(A=th[0], B=min(th[1], BMAX), G0=2.2, GS=0.15); L = 0
    for s in S:
        p = unmask.prob(F[s], c); K = KEYS[s]
        L += 0.3 * ((p - K) ** 2).mean() + 0.5 * ((p.max(0) - K.max(0)) ** 2).mean()      # the scorer's cell + teacher Brier
    return L / len(S)
def fit(S):
    best = min((minimize(loss, x0, args=(S,), method='Nelder-Mead') for x0 in ([-3, 0.8], [-4, 1.0], [-2, 0.4])), key=lambda r: r.fun)
    return best.x, best.fun
th, l = fit(STUD)
print('all-public fit A, B =', th.round(3), 'loss', round(l, 4), ' (all-zero submission loss', round(np.mean([0.3 * KEYS[s].mean() + 0.5 * KEYS[s].max(0).mean() for s in STUD]), 4), ')')
lo = []
for s in STUD:
    t2, _ = fit([x for x in STUD if x != s]); lo.append(loss(t2, [s]))
    print('  leave out', s, 'A,B', t2.round(2), 'held-out loss %.4f  zero-loss %.4f' % (lo[-1], 0.3 * KEYS[s].mean() + 0.5 * KEYS[s].max(0).mean()))
print('leave-one-student-out mean loss', round(float(np.mean(lo)), 4))
json.dump(dict(A=float(th[0]), B=float(min(th[1], BMAX)), G0=2.2, GS=0.15), open('const.json', 'w'))
