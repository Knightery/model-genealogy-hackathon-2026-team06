"""What does a same-source continuation (DOSE) look like after a mid-run bf16 save?  Planted truth, real bf16 rounding.
hub1 (stored) -> +u1 -> save n1 -> continue +u2 -> save n2 ;  hub2 (stored) -> +x -> save n1'.
cos(u1,x)=c (repeatability), cos(u1,u2)=rho12, cos(u2,x)=rho2x.  DOSE with independent noise: rho2x = rho12.  NEW: rho2x = 0.
"""
import json, numpy as np
from rsim import bf16, lowrank, cosine
def unit(rng, n, m, r, against=()):
    v = lowrank(rng, n, m, r)
    for b in against: v = v - (v * b).sum() * b
    return v / np.linalg.norm(v)
def one(s1, ratio, c, rho12, rho2x, seed=0, n=1536, m=1536, r=16, sigw=0.02):
    rng = np.random.default_rng(seed)
    W = (rng.standard_normal((n, m)) * sigw).astype(np.float32); wn = np.linalg.norm(W.astype(np.float64))
    H1 = bf16(W); H2 = bf16((W + 0.0133 * wn * unit(rng, n, m, 64)).astype(np.float32))
    b1 = unit(rng, n, m, r); b2 = unit(rng, n, m, r, (b1,)); b3 = unit(rng, n, m, r, (b1, b2))
    x = c * b1 + np.sqrt(1 - c * c) * b2
    be = (rho2x - rho12 * c) / np.sqrt(1 - c * c); ga = np.sqrt(1 - rho12**2 - be**2)
    u1 = s1 * wn * b1; u2 = ratio * s1 * wn * (rho12 * b1 + be * b2 + ga * b3); xx = s1 * wn * x
    n1f = (H1 + u1).astype(np.float32); n1 = bf16(n1f); n2 = bf16((n1f + u2).astype(np.float32)); n1p = bf16((H2 + xx).astype(np.float32))
    d1 = n1.astype(np.float64) - H1; d2 = n2.astype(np.float64) - n1; dx = n1p.astype(np.float64) - H2
    return dict(s1=s1, ratio=ratio, c=c, rho12=rho12, rho2x=rho2x, c11=cosine(d1, dx), c12=cosine(d1, d2), c21=cosine(d2, dx),
                c_path=cosine(d1 + d2, dx), robs1=float(np.linalg.norm(d1) / wn), robs2=float(np.linalg.norm(d2) / wn),
                beta_obs=float((d2 * dx).sum() / (d1 * dx).sum()), beta_true=float((u2 * xx).sum() / (u1 * xx).sum()))
rows = []
for rho in [0.16, 0.24, 0.32]:
    for mode, r2x in [('DOSE', rho), ('HALF', rho / 2), ('NEW', 0.0)]:
        o = one(2.4e-3, 0.19, 0.36, rho, r2x, seed=11); o['mode'] = mode; rows.append(o)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()}, flush=True)
json.dump(rows, open('../../results/TheoryReferee/dose_c21.json', 'w'), indent=1)
