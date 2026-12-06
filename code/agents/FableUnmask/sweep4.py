"""Sibling-reference variants (separately labelled): LOSO loss on public students with per-family panels."""
import os, json, numpy as np, unmask, harness, load
from lib import *
from scipy.optimize import minimize
STUD = harness.STUD; KEYS = harness.KEYS
fam = load.families()
have = [x[len('ref_sib_'):-4] for x in sorted(os.listdir(f'{OUT}/grid_k3')) if x.startswith('ref_sib_') and os.path.exists(f'{OUT}/grid_k3/o_' + x)]
print('sibling files with teacher and placebo grids:', have)
OWN = {'G12': ['gemma3_4b', 'gemma3_27b'], 'G31': ['gemma3_4b', 'gemma3_12b', 'gemma3_27b'], 'O21': ['gptoss_120b'],
       'A9': ['apertus11_4b', 'apertus_70b'], 'L70': ['llama31_8b', 'llama32_3b']}
FAMOF = {'gemma3_4b': 'G', 'gemma3_12b': 'G', 'gemma3_27b': 'G', 'gptoss_120b': 'O21', 'apertus11_4b': 'A9', 'apertus_70b': 'A9', 'llama31_8b': 'L70', 'llama32_3b': 'L70'}
def sibs(s, mode):
    f = fam[s]; own = [x for x in OWN[f] if x in have]
    cross = [x for x in have if FAMOF[x] != ('G' if f in ('G12', 'G31') else f)]
    return tuple({'none': [], 'cross': cross, 'own': own, 'both': cross + own}[mode])
def run(tag, mode):
    F = {s: unmask.features(s, sibs(s, mode)) for s in STUD}
    def loss(th, S):
        c = dict(unmask.CONST, A=th[0], B=min(th[1], 2.0)); L = 0
        for s in S:
            p = unmask.prob(F[s], c); K = KEYS[s]
            L += 0.3 * ((p - K) ** 2).mean() + 0.5 * ((p.max(0) - K.max(0)) ** 2).mean()
        return L / len(S)
    def fit(S):
        return min((minimize(loss, x0, args=(S,), method='Nelder-Mead') for x0 in ([-3, 0.8], [-4, 1.0], [-5, 1.6])), key=lambda r: r.fun)
    b = fit(STUD); lo = [loss(fit([x for x in STUD if x != s]).x, [s]) for s in STUD]
    aucs = [auc(F[s]['u'], KEYS[s]) for s in STUD if KEYS[s].sum()]
    print(f'{tag:28s} A,B {b.x.round(2)} in {b.fun:.4f} LOSO {np.mean(lo):.4f} | AUC mean {np.mean(aucs):.3f} | rms_z1 untouched {F["1332fa"]["rms_z1"]:.2f} {F["f1321c"]["rms_z1"]:.2f} trained min {min(F[s]["rms_z1"] for s in STUD if KEYS[s].sum()):.2f} | ' + ' '.join(f'{s[:4]}:{v:.3f}' for s, v in zip(STUD, lo)), flush=True)
    return F
if __name__ == '__main__':
    unmask.MATCH = dict(unmask.MATCH, muse=('o_luna', 0.7))
    for mode in ['none', 'cross', 'own', 'both']:
        F = run(f'muse-luna; siblings: {mode}', mode)
        if mode in ('own', 'both'):
            for s in ['1332fa', 'f1321c']:
                print('   ', s, 'max |u|', np.abs(F[s]['u']).max().round(2), 'top cell', TEACHERS[int(F[s]['u'].max(0).argmax())], 'sibs', sibs(s, mode))
