"""Robustness of the pillar-1 numbers to the weight law (Student-t, 4 d.o.f.) and to update rank (2, 16, 128)."""
import json, numpy as np
from rsim import run
rows = []
for tdf, r in [(None, 16), (4, 16), (None, 2), (4, 2), (None, 128)]:
    for s1 in ([2.0e-3, 2.5e-3] if tdf is None else [3.0e-3, 4.5e-3]):
        b = run('B', s1, s1, s1, 0.4, seed=21, r=r, tdf=tdf); b.pop('_arrays')
        p = run('Bp', s1, 0.2 * s1, 0.2 * s1, 1.0, rho12=0.0, seed=21, r=r, tdf=tdf); p.pop('_arrays')
        a = run('A', s1 / 2, s1 / 5, s1 / 5, 1.0, seed=21, r=r, tdf=tdf); a.pop('_arrays')
        row = dict(weights='gauss' if tdf is None else f't{tdf}', rank=r, s1=s1, B_flip=b['pnz1'], B_robs=float(b['robs1']), B_ratio=b['cos_match'] / 0.4, B_sib=b['cos_sib'],
                   Bp_cos12_unrelated=p['cos_12'], A_flip=a['pnz1'], A_sib=a['cos_sib'], A_cos12=a['cos_12'], A_cos23=a['cos_23'])
        rows.append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
json.dump(rows, open('../../results/TheoryReferee/rrobust.json', 'w'), indent=1)
