"""cells_<ver>.json for every student with an lp file + a submission from FableUnmask alone, scored offline."""
import sys, json, glob, os
import numpy as np, unmask
from lib import *
ver = sys.argv[1] if len(sys.argv) > 1 else 'v1'
SIB = len(sys.argv) > 2 and sys.argv[2] == 'sib'      # separately labelled same-family-sibling variant
PRE = 'sibcells' if SIB else 'cells'; SUBPRE = 'sibsub' if SIB else 'sub'
if ver == 'v5' and os.path.exists(f'{OUT}/{PRE}_v5.json'):
    sys.exit('v5 is frozen (FableCap reads it as is); write a new version name instead')
gd = f'{OUT}/grid_k{unmask.CLIP:g}'
FAM = json.load(open(f'{P}/data/families.json'))
full = {}; split = {}
for fam, v in FAM.items():
    if isinstance(v, dict) and 'split' in v:
        for sid, sp in v['split'].items():
            full[sid[:6]] = sid; split[sid[:6]] = (fam, sp)
ids = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{gd}/*.npz') if not os.path.basename(f).startswith(('ref_', 'o_', 'tw_', 'rc_', 'rb_')))
out = {'_meta': {'rows': CAPS, 'cols': TEACHERS, 'const': unmask.CONST, 'clip': unmask.CLIP,
                 'fields': 'p = calibrated probability; u = final cell z (T2 z for 6 columns, matched-placebo contrast z for beam/maverick); z1 = refs-only z; z2 = refs + teacher-weight nuisance z; trained = trained-at-all statistic; placebo = never-trained source residuals (nats/char, clipped)'}}
sub = {}
for s in ids:
    f = unmask.features(s, unmask.own_sibs(s) if SIB else ()); p = unmask.prob(f)
    out[s] = {'p': p.round(4).tolist(), 'u': f['u'].round(3).tolist(), 'z1': f['z1'].round(3).tolist(), 'z2': f['z2'].round(3).tolist(),
              'resid': f['t1'].round(5).tolist(), 'resid_tw': f['t2'].round(5).tolist(),
              'u_raw': f['u_raw'].round(3).tolist(), 'cap_profile': f['cap_profile'].round(3).tolist(), 'rms_z1': round(f['rms_z1'], 3), 'colmax_u': f['u'].max(0).round(3).tolist(), 'n_cols_u3': int((f['u'].max(0) >= 3).sum()),
              **({'d_rb': f['d_rb'].round(3).tolist(), 'u_norb': f['u_norb'].round(3).tolist(), 'energy': f.get('energy')} if 'd_rb' in f else {}),
              'trained': round(f['trained'], 4), 'a_beam': round(f['a_beam'], 4), 'a_mav': round(f['a_mav'], 4), 'has_placebo': bool(f['has_placebo']), 'placebo': f['placebo']}
    if s in full and split[s][1] in ('public', 'private'):
        sub['henryac/' + full[s]] = {c: {t: float(round(p[i, j], 4)) for j, t in enumerate(TEACHERS)} for i, c in enumerate(CAPS)}
json.dump(out, open(f'{OUT}/{PRE}_{ver}.json', 'w'))
json.dump(sub, open(f'{OUT}/{SUBPRE}_{ver}.json', 'w'))
chal = [s for s in full if split[s][1] in ('public', 'private')]
print('students with lp', len(ids), '| challenge students', len(chal), 'covered', len(sub), 'missing', sorted(set(chal) - set(ids)), '| without placebo', [s for s in ids if s in out and not out[s]['has_placebo'] and s in chal])
