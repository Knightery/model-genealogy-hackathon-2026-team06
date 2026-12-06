import numpy as np, est, unmask
from lib import *
np.set_printoptions(linewidth=200, precision=2, suppress=True)
P1, P2, _ = unmask._panels(); sd1, sd2, sdc = unmask._nulls()
for s in ['5ea7dc', '397bf0']:
    K = key(s)
    f = unmask.features(s)
    zr1 = P1.table('rb_' + s, 'loto', True) / sd1; zr2 = P2.table('rb_' + s, 'loto', True) / sd2
    print('=====', s, 'keys beam M, ergo IF, large A')
    print('student u'); print(show(f['u'], K))
    print('restored copy as pseudo-student: z1 (refs only)'); print(show(zr1, K))
    print('restored copy as pseudo-student: z2 (tw nuisance)'); print(show(zr2, K))
    print('student z1 - restored z1'); print(show(f['z1'] - zr1, K))
    print('student z2 - restored z2'); print(show(f['z2'] - zr2, K))
    # restored copy as an extra reference (self-derived control)
    for tw, Pn, sd in [(0, P1, sd1), (2, P2, sd2)]:
        yrb = Pn.y('rb_' + s); y = Pn.y(s)
        X = np.c_[Pn.X, yrb]
        r, _ = Pn.resid(y, X, 'loto', True)
        T = cell_mean(r, Pn.cidx, 32).reshape(4, 8)
        print(f'student with restored copy as extra regressor (tw={tw}): resid x100'); print(show(100 * T, K))
        print('   ranks of beam M, ergo IF, large A:', ranks(T, [('beam', 'math'), ('ergo', 'IF'), ('large', 'agentic')]), 'AUC', round(auc(T, K), 3))
    for nm, T in [('u', f['u']), ('z1', f['z1']), ('z1-rb', f['z1'] - zr1), ('z2-rb', f['z2'] - zr2), ('rb z1', zr1), ('rb z2', zr2), ('u + (z1 - rb z1)', f['u'] + f['z1'] - zr1)]:
        print(f'   {nm:18} ranks beam M, ergo IF, large A:', ranks(T, [('beam', 'math'), ('ergo', 'IF'), ('large', 'agentic')]), 'AUC', round(auc(T, K), 3))
