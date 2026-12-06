import json, numpy as np, lib
from lib import *
from scipy.optimize import nnls
from harness import STUD, KEYS, report
np.set_printoptions(linewidth=220, precision=3, suppress=True)
J = json.load(open(f'{P}/results/LoraSpill/spill_qwen25_7b.json'))
V0 = json.load(open(f'{OUT}/cells_v0.json'))
OTH = ['o_dsflash', 'o_haiku', 'o_hydrogen', 'o_kimi', 'o_luna']
SRC = TEACHERS + OTH
def pc(d): return np.array([[d[s][c]['lp'] / d[s][c]['n_chars'] for s in SRC] for c in CAPS])   # 4 x 13
L0 = pc(J['lp0'])
ad = [a for a in J['adapters'] if '|' not in a and not a.startswith('o_')]
S = {a: pc(J['adapters'][a]) - L0 for a in ad}
print('adapters', ad)
common = np.mean([S[a] for a in ad], 0)
tabs = {}; tabs2 = {}
for s in STUD:
    if 'placebo' not in V0[s]: continue
    E = np.c_[np.array(V0[s]['resid']), np.array([V0[s]['placebo'][o]['resid'] for o in OTH]).T]   # 4 x 13
    A = np.stack([S[a].ravel() for a in TEACHERS] + [np.ones(52), -np.ones(52)], 1)
    coef, rn = nnls(A, E.ravel())
    fit = (A @ coef).reshape(4, 13)
    print(s, 'nnls coef', dict(zip([t[:5] for t in TEACHERS], coef[:8].round(2))), 'icpt', (coef[8] - coef[9]).round(3), 'R2', 1 - ((E - fit) ** 2).sum() / ((E - E.mean()) ** 2).sum(), 'key teachers', [t for j, t in enumerate(TEACHERS) if KEYS[s][:, j].any()])
    # generic removal: regress E on the common component (+icpt) using placebo cells only, residual
    pm = np.zeros((4, 13), bool); pm[:, 8:] = True
    X = np.c_[np.ones(20), common[pm]]
    b = np.linalg.lstsq(X, E[pm], rcond=None)[0]
    R = E - b[0] - b[1] * common
    print('   placebo slope on common', b.round(3), 'placebo resid sd', R[pm].std().round(3))
    tabs[s] = R[:, :8]
    tabs2[s] = (E - fit)[:, :8]
ST = [s for s in STUD if s in tabs]
import harness
harness.STUD = ST
report('v0', {s: np.array(V0[s]['resid']) for s in ST})
report('v0 - placebo-fit common spill', tabs, verbose=True)
report('v0 - nnls spill fit', tabs2)
