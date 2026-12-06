"""Estimator x public student table for FINDINGS.md (public students only; keys used for evaluation only)."""
import numpy as np, est, unmask, harness
from lib import *
STUD = harness.STUD; KEYS = harness.KEYS
rows = []
def add(name, tabs):
    aucs = {s: auc(tabs[s], KEYS[s]) for s in STUD if KEYS[s].sum()}
    ps = np.concatenate([tabs[s].ravel() for s in STUD]); pl = np.concatenate([KEYS[s].ravel() for s in STUD])
    hv = np.concatenate([[tabs[s][CAPS.index(c), TEACHERS.index(t)] for t, c in HIDDEN[s]] for s in HIDDEN])
    cut = np.median(hv)
    fp = [int((tabs[s] >= cut).sum()) for s in ('1332fa', 'f1321c')]
    tp = sum(int(((tabs[s] >= cut) & (KEYS[s] == 1)).sum()) for s in STUD); fpk = sum(int(((tabs[s] >= cut) & (KEYS[s] == 0)).sum()) for s in STUD if KEYS[s].sum())
    hid = '; '.join(f"{s[:6]} {'/'.join(map(str, ranks(tabs[s], HIDDEN[s])))}" for s in HIDDEN)
    rows.append(f"| {name} | " + ' | '.join(f'{aucs[s]:.2f}' for s in aucs) + f" | {np.mean(list(aucs.values())):.2f} | {auc(ps, pl):.2f} | {hid} | {fp[0]} / {fp[1]} | {tp} of 27, {fpk} false |")
P0 = est.Panel('flat', 0); Pc = est.Panel('c', 0); P3 = est.Panel('flat', 3); P3.lam = 1.0
T = lambda Pn, mode, centre: {s: Pn.table(s, mode, centre) for s in STUD}
add('(a) v0: flat, OLS on 10 refs, residual cell mean', T(P0, 'ols', False))
add('(a) same, cell t (mean / se over prompts)', {s: P0.table(s, 'ols', False, 't') for s in STUD})
add('(a) ridge cross-fitted by prompt', T(P0, 'ridge', False))
add('(a) weights from within-cell variation only', T(P0, 'demean', False))
add('(a) content-only variant c, OLS', T(Pc, 'ols', False))
Prc = est.Panel('rc', 0); add('(a) reasoning in native channel (rc), OLS', T(Prc, 'ols', False))
for (a, b) in [(0, 128), (64, 256), (256, 1024), (64, None)]:
    Pb = est.Panel('flat', 0, a=a, b=b); add(f'(b) characters [{a}, {b if b else "end"}), OLS', T(Pb, 'ols', False))
add('(c) factor model, 3 panel factors', T(P0, 'pca3', False)); add('(c) factor model, 5 panel factors', T(P0, 'pca5', False))
add('(e1) + per-prompt centring', T(P0, 'ols', True))
add('(e2) + token log-prob floored at -3 nats', T(P3, 'ols', True))
add('(e3) + leave-one-teacher-out ridge, z vs pseudo-students (z1)', {s: P3.z(s, 'loto', True) for s in STUD})
F = {s: unmask.features(s) for s in STUD}
add('(e4) + Beam and Maverick real-weight nuisance regressors (z2)', {s: F[s]['z2'] for s in STUD})
import copy
m0 = dict(unmask.MATCH); k0 = unmask.KAPPA
unmask.MATCH = {k: v for k, v in m0.items() if k != 'muse'}; unmask.KAPPA = 0.0; unmask._S.clear()
G = {s: unmask.features(s) for s in STUD}
add('(e5) + matched never-trained source for beam / maverick columns', {s: G[s].get('u_norb', G[s]['u_raw']) for s in STUD})
unmask.MATCH = m0; unmask._S.clear(); G = {s: unmask.features(s) for s in STUD}
add('(e6) + muse against 0.7 x o_luna', {s: G[s].get('u_norb', G[s]['u_raw']) for s in STUD})
unmask.KAPPA = k0; unmask._S.clear(); F = {s: unmask.features(s) for s in STUD}
add('(e7) v5 final z: + large / inkling neighbour charge 0.65, gpt-oss restored copy', {s: F[s]['u'] for s in STUD})
add('(e7) v5 probability p', {s: unmask.prob(F[s]) for s in STUD})
FS = {s: unmask.features(s, unmask.own_sibs(s)) for s in STUD}
add('(sib) v5 p with same-family different-size siblings (separately labelled)', {s: unmask.prob(FS[s]) for s in STUD})
print('| estimator | ' + ' | '.join(s for s in STUD if KEYS[s].sum()) + ' | mean | pooled | hidden-cell ranks of 32 (378bfb beam R/beam M/inkling IF/inkling A; d0f25b muse R/large M/large IF/large A; 5ea7dc, 397bf0 beam M/ergo IF; fe289b large M/inkling IF) | false cells 1332fa / f1321c at the cut keeping half the hidden cells | keyed cells found at that cut |')
print('|' + '---|' * (len([s for s in STUD if KEYS[s].sum()]) + 6))
print('\n'.join(rows))
