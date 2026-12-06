"""Capability inside a truly present teacher: top-1 hit and within-column AUC over the 15 partial-capability columns
of the public keyed students (evaluation only)."""
import numpy as np, est, unmask, harness
from lib import *
STUD = [s for s in harness.STUD if harness.KEYS[s].sum()]; KEYS = harness.KEYS
COLS = [(s, j) for s in STUD for j in range(8) if 0 < KEYS[s][:, j].sum() < 4]
def ev(name, tabs):
    hit = 0; aucs = []; miss = []
    for s, j in COLS:
        col, k = tabs[s][:, j], KEYS[s][:, j]
        h = k[np.nanargmax(col)] > 0; hit += h
        aucs.append(auc(col, k))
        if not h: miss.append(f'{s[:4]}/{TEACHERS[j][:4]}')
    print(f'{name:46s} top-1 {hit:2d} of {len(COLS)} (chance {sum(KEYS[s][:, j].mean() for s, j in COLS):.1f})  within-column AUC {np.mean(aucs):.2f}  misses {" ".join(miss)}', flush=True)
F = {s: unmask.features(s) for s in STUD}
ev('u (v3)', {s: F[s]['u'] for s in STUD}); ev('u_raw', {s: F[s]['u_raw'] for s in STUD}); ev('z1', {s: F[s]['z1'] for s in STUD}); ev('z2', {s: F[s]['z2'] for s in STUD})
ev('t1 raw residual', {s: F[s]['t1'] for s in STUD}); ev('t2 raw residual', {s: F[s]['t2'] for s in STUD})
for variant, clip in [('c', 3), ('c', 0), ('flat', 0), ('flat', 1)]:
    Pa = est.Panel(variant, clip); Pa.lam = 1.0; Pb = est.Panel(variant, clip, tw=('beam', 'maverick')); Pb.lam = 1.0
    ev(f'{variant} k{clip} refs-only z', {s: Pa.z(s, 'loto', True) for s in STUD}); ev(f'{variant} k{clip} tw-nuisance z', {s: Pb.z(s, 'loto', True) for s in STUD})
    ev(f'{variant} k{clip} refs-only z, no prompt centring', {s: Pa.z(s, 'loto', False) for s in STUD})
for (a, b) in [(0, 64), (0, 128), (64, 256), (128, 512), (256, None)]:
    Pa = est.Panel('flat', 3, a=a, b=b); Pa.lam = 1.0; Pb = est.Panel('flat', 3, a=a, b=b, tw=('beam', 'maverick')); Pb.lam = 1.0
    ev(f'flat k3 chars [{a},{b}) refs-only z', {s: Pa.z(s, 'loto', True) for s in STUD}); ev(f'flat k3 chars [{a},{b}) tw z', {s: Pb.z(s, 'loto', True) for s in STUD})
# double-centred versions (remove teacher column mean and capability row mean inside the student)
def dc(T): return T - T.mean(0, keepdims=True) - T.mean(1, keepdims=True) + T.mean()
ev('u double-centred', {s: dc(F[s]['u_raw']) for s in STUD}); ev('z1 double-centred', {s: dc(F[s]['z1']) for s in STUD}); ev('z2 double-centred', {s: dc(F[s]['z2']) for s in STUD})
# capability row centred with the columns of the other 7 teachers (leave-own-column-out row mean)
def rc(T):
    out = T.copy()
    for j in range(8): out[:, j] = T[:, j] - np.delete(T, j, 1).mean(1)
    return out
ev('u minus row mean of other teachers', {s: rc(F[s]['u_raw']) for s in STUD}); ev('z1 minus row mean of other teachers', {s: rc(F[s]['z1']) for s in STUD})
ev('z1 minus row MEDIAN of other teachers', {s: F[s]['z1'] - np.stack([np.median(np.delete(F[s]['z1'], j, 1), 1) for j in range(8)], 1) for s in STUD})
