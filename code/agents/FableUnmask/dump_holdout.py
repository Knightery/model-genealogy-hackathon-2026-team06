"""cells_v5_holdout.json: the eight untouched Gemma-12B holdout checkpoints through the FROZEN v5 code and constants
(agents/FableUnmask/v5_frozen/, a read-only copy taken when cells_v5.json was written).  No refit: the holdout
students enter no calibration, no null and no panel; each is processed alone like every other student."""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f'{HERE}/v5_frozen')
import numpy as np, unmask
from lib import *
HOLD = ['a94957', '9082a3', 'b46506', 'cb47cd', '1b0600', '7a7632', 'ab8c9a', '910f15']
gd = f'{OUT}/grid_k{unmask.CLIP:g}'
V5 = json.load(open(f'{OUT}/cells_v5.json'))
assert unmask.CONST == V5['_meta']['const'], 'frozen constants differ from cells_v5.json'
# the frozen code must reproduce cells_v5.json on students already in it
chk = max(float(np.abs(unmask.prob(unmask.features(s)) - np.array(V5[s]['p'])).max()) for s in ['378bfb', '1332fa', '5ea7dc', 'fe289b'])
out = {'_meta': {'rows': CAPS, 'cols': TEACHERS, 'const': unmask.CONST, 'clip': unmask.CLIP, 'version': 'v5 (frozen copy agents/FableUnmask/v5_frozen)',
                 'reproduces_cells_v5_max_abs_diff_p': chk, 'written_utc': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), 'missing': []}}
for s in HOLD:
    if not (os.path.exists(f'{gd}/{s}.npz') and os.path.exists(f'{gd}/o_{s}.npz')):
        out['_meta']['missing'].append(s); continue
    f = unmask.features(s); p = unmask.prob(f)
    out[s] = {'p': p.round(4).tolist(), 'u': f['u'].round(3).tolist(), 'u_raw': f['u_raw'].round(3).tolist(), 'cap_profile': f['cap_profile'].round(3).tolist(),
              'z1': f['z1'].round(3).tolist(), 'z2': f['z2'].round(3).tolist(), 'resid': f['t1'].round(5).tolist(), 'resid_tw': f['t2'].round(5).tolist(),
              'rms_z1': round(f['rms_z1'], 3), 'colmax_u': f['u'].max(0).round(3).tolist(), 'n_cols_u3': int((f['u'].max(0) >= 3).sum()),
              'trained': round(f['trained'], 4), 'a_beam': round(f['a_beam'], 4), 'a_mav': round(f['a_mav'], 4), 'has_placebo': bool(f['has_placebo']), 'placebo': f['placebo']}
    assert f['has_placebo']
tmp = f'{OUT}/.cells_v5_holdout.tmp'
json.dump(out, open(tmp, 'w')); os.replace(tmp, f'{OUT}/cells_v5_holdout.json')
done = [s for s in HOLD if s in out]
print(f"HOLDOUT {len(done)} of 8 written (reproduction check max |dp| {chk:.2e}); missing {out['_meta']['missing']}")
for s in done:
    p = np.array(out[s]['p'])
    print(f"  {s} rms_z1 {out[s]['rms_z1']} max p {p.max():.3f} cells p>=0.5: {int((p >= .5).sum())} top u cell {CAPS[int(np.array(out[s]['u']).max(1).argmax())]}/{TEACHERS[int(np.array(out[s]['u']).max(0).argmax())]} {np.array(out[s]['u']).max():.1f}")
