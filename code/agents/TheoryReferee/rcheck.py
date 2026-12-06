"""Closed forms of pillar 1 checked against rsim.py (planted truth).  Output: results/TheoryReferee/rcheck.json"""
import json, numpy as np
from scipy.stats import norm, multivariate_normal
from rsim import run, cosine, ulp

def h(x):
    f = x - np.floor(x)
    return f * (1 - f)

def L(a, b, rho):
    """P(X>a, Y>b) for standard bivariate normal with correlation rho."""
    if abs(rho) > 0.999999:
        return float(norm.cdf(-max(a, b))) if rho > 0 else float(max(0.0, norm.cdf(-a) - norm.cdf(b)))
    return float(multivariate_normal.cdf([-a, -b], mean=[0, 0], cov=[[1, rho], [rho, 1]]))

# ---- Gaussian-marginal closed forms, per element with sigma = sd(u)/q
def A_second_moment(sig, K=20):       # E d^2 / q^2, dithered (model A)
    k = np.arange(1, K + 1)
    return sig**2 + 1 / 6 - np.sum(np.exp(-2 * np.pi**2 * k**2 * sig**2) / (np.pi**2 * k**2))

def B_second_moment(sig, K=60):       # E Q(u)^2 / q^2, deterministic (model B)
    k = np.arange(1, K + 1)
    return float(np.sum((2 * k - 1) * 2 * norm.cdf(-(k - 0.5) / sig)))

def B_cross(sig1, sig2, c, K=6):      # E Q(u)Q(u') / q^2, corr(u,u') = c
    tot = 0.0
    for j in range(1, K + 1):
        a = (j - 0.5) / sig1
        if a > 7: break
        for k in range(1, K + 1):
            b = (k - 0.5) / sig2
            if b > 7: break
            tot += 2 * (L(a, b, c) - L(a, b, -c))
    return tot

def binade_table(q):
    e, n = np.unique(np.round(np.log2(q)).astype(int), return_counts=True)
    return e, n

def B_predict(q, s_abs1, s_abs2, c):
    """Mixture over binades of the Gaussian deterministic closed form -> (E|d1|^2, E|d2|^2, E<d1,d2>)."""
    e, n = binade_table(q)
    m1 = m2 = x = 0.0
    for ee, nn in zip(e, n):
        qq = 2.0**ee
        s1, s2 = s_abs1 / qq, s_abs2 / qq
        if s1 > 12:      # fine grid: Q(u) = u + uniform error
            a, b, cc = s1**2 + 1 / 12, s2**2 + 1 / 12, c * s1 * s2
        else:
            a, b, cc = B_second_moment(s1), B_second_moment(s2), B_cross(s1, s2, c, K=int(4 * max(s1, s2)) + 3)
        m1 += nn * qq**2 * a; m2 += nn * qq**2 * b; x += nn * qq**2 * cc
    return m1, m2, x

if __name__ == '__main__':
    out = {}
    # 1. model A element-wise conditional formulas, evaluated on the planted u
    o = run('A', 1.0e-3, 0.4e-3, 0.4e-3, 1.0, seed=1)
    a = o['_arrays']; q = a['q']
    f = lambda x: float(np.sum(x))
    chk = {
        'E_d2':      (f(a['d1']**2), f(a['uX']**2 + q**2 * h(a['uX'] / q))),
        'disjoint':  (f(a['d1'] * a['d1p']), f(a['uX'] * a['uXp'])),
        'sibling':   (f(a['d1'] * a['dy']), f(a['uX'] * a['uY'] + q**2 * (h(a['uX'] / q) + h(a['uY'] / q) - h((a['uX'] - a['uY']) / q)) / 2)),
        'consecutive': (f(a['d1'] * a['d2']), f(a['uX'] * a['u2'] - q**2 * (h(a['uX'] / q) + h(a['u2'] / q) - h((a['uX'] + a['u2']) / q)) / 2)),
        'pnz':       (float(np.mean(a['d1'] != 0)), float(np.mean(np.minimum(np.abs(a['uX'] / q), 1)))),
    }
    # lag-2 on one chain (steps 1 and 3): second difference of h
    u1, u2, u3 = a['uX'] / q, a['u2'] / q, a['u3'] / q
    chk['lag2'] = (f(a['d1'] * a['d3']), f(q**2 * (u1 * u3 + (h(u1 + u2 + u3) - h(u2 + u3) - h(u1 + u2) + h(u2)) / 2)))
    out['A_elementwise_sim_vs_formula'] = {k: dict(sim=v[0], formula=v[1], rel_err=(v[0] - v[1]) / abs(v[1])) for k, v in chk.items()}
    # debiased estimators under A
    sib_hat = f(a['d1'] * a['dy']) - f(q**2 * (h(a['uX'] / q) + h(a['uY'] / q) - h((a['uX'] - a['uY']) / q)) / 2)
    out['A_oracle_debiased_sibling_cos'] = sib_hat / np.sqrt(f(a['uX']**2) * f(a['uY']**2))
    # 2. model B: identity d = q*round(u/q)
    o = run('B', 2.0e-3, 0.8e-3, 0.8e-3, 0.5, seed=1)
    b = o['_arrays']; q = b['q']
    Q = lambda u: q * np.round(u / q)
    out['B_identity_frac_exact'] = float(np.mean(b['d1'] == Q(b['uX'])))
    out['B_identity_norm_ratio'] = float(np.sum(b['d1']**2) / np.sum(Q(b['uX'])**2))
    # 3. model B Gaussian mixture closed form vs simulation, several (s, c)
    rowsB = []
    for s in [1.0e-3, 2.0e-3, 3.0e-3]:
        for c in [0.3, 0.5, 0.8, 1.0]:
            o = run('B', s, 0.4 * s, 0.4 * s, c, seed=2)
            b = o['_arrays']; q = b['q']; N = q.size
            sabs = s * b['wn'] / np.sqrt(N)
            m1, m2, x = B_predict(q, sabs, sabs, c)
            rowsB.append(dict(s=s, c=c, sim_robs=float(o['robs1']), pred_robs=float(np.sqrt(m1) / b['wn']),
                              sim_cos=o['cos_match'], pred_cos=x / np.sqrt(m1 * m2), sim_pnz=o['pnz1']))
            print(rowsB[-1], flush=True)
    out['B_gaussian_mixture'] = rowsB
    # 4. Bp identity for the second step: d2 = Q(u1+u2) - Q(u1)
    o = run('Bp', 2.0e-3, 0.8e-3, 0.8e-3, 1.0, seed=3)
    b = o['_arrays']; q = b['q']; Q = lambda u: q * np.round(u / q)
    pred = Q(b['uX'] + b['u2']) - Q(b['uX'])
    out['Bp_identity_frac_exact'] = float(np.mean(b['d2'] == pred))
    out['Bp_cos12_sim_vs_identity'] = (o['cos_12'], cosine(Q(b['uX']), pred))
    json.dump(out, open('../../results/TheoryReferee/rcheck.json', 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != 'B_gaussian_mixture'}, indent=1, default=float))
