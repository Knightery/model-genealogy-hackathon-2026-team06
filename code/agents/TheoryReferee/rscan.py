"""Scans: (1) mixed model Bp, planted physical cos(u1,u2)=rho -> stored cos_12; (2) model B attenuation vs flip rate; (3) z histogram."""
import json, numpy as np
from rsim import run
out = {'Bp_rho_scan': [], 'B_atten': [], 'A_scan': []}
for s1 in [2.0e-3, 2.6e-3]:
    for ratio in [0.2, 0.3]:
        for rho in [0.0, 0.15, 0.3, 0.5]:
            o = run('Bp', s1, ratio * s1, ratio * s1, 1.0, rho12=rho, seed=5); a = o.pop('_arrays')
            row = dict(s1=s1, s2_over_s1=ratio, rho12=rho, robs1=o['robs1'], robs2=o['robs2'], pnz1=o['pnz1'], pnz2=o['pnz2'], cos12=o['cos_12'])
            out['Bp_rho_scan'].append(row); print({k: round(float(v), 5) for k, v in row.items()}, flush=True)
for s1 in [1.0e-3, 1.5e-3, 2.0e-3, 2.5e-3, 3.0e-3, 4.0e-3]:
    for c in [0.3, 0.4, 0.5, 0.65]:
        o = run('B', s1, s1, s1, c, seed=6); a = o.pop('_arrays')
        z = np.round(a['d1'] / a['q']).astype(int)
        row = dict(s1=s1, c=c, robs1=o['robs1'], pnz1=o['pnz1'], raw=o['cos_match'], ratio=o['cos_match'] / c,
                   z1=float(np.mean(np.abs(z) == 1)), z2=float(np.mean(np.abs(z) == 2)), zother=float(np.mean(np.abs(z) > 2)))
        out['B_atten'].append(row); print({k: round(float(v), 5) for k, v in row.items()}, flush=True)
json.dump(out, open('../../results/TheoryReferee/rscan.json', 'w'), indent=1, default=float)
