"""Stage count and dose from the erosion of a vendor parity comb (Llama-70B, gpt-oss attention). ONE checkpoint.
Per tensor: parity contrast g_k = (even-odd)/(even+odd) of binade [2^k, 2^(k+1)) (trend-free estimator), survival
S_k = g_k / pristine.  Each re-store multiplies S_k by lam(sd / spacing_k), lam(s) = sum_j (-1)^j P(round(d/u) = j).
From the two finest binades that still hold a comb (a = finer, b = a + 1):
  single kick: sd1 from S_b, predicted S_a;   equal kicks: (N_eff, sd) solving both;   peeling: sd of the residual.
usage: combdose.py <hist_dir> <out_dir> <family L70|O21> <id6> [...]"""
import sys, os, re, json
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kick as K

J = np.arange(-40, 41)


def lam(s):
    s = max(float(s), 1e-6)
    return float(((-1.0) ** np.abs(J) * (ndtr((J + .5) / s) - ndtr((J - .5) / s))).sum())


def inv_lam(S):
    """sd/spacing of the single Gaussian kick that leaves survival S (0 < S < 1)."""
    return brentq(lambda s: lam(s) - S, 0.05, 1.6)


def gamma(F, k):
    c, n = K.comb(F, k, 8, 120)
    return c / (2 - c), n


def analyse(F, pristine, kmin=-8, kmax=-3, minn=2e5):
    g = {}
    for k in range(kmin, kmax + 1):
        v, n = gamma(F, k)
        if n >= minn:
            g[k] = v
    S = {k: g[k] / pristine(k, g) for k in g}
    act = [k for k in sorted(S) if 0.03 < S[k] < 0.985]
    out = dict(gamma={str(k): g[k] for k in g}, S={str(k): S[k] for k in S})
    if not act:
        return out
    a = act[0]; b = a + 1
    ua = 2.0 ** (a - 7)
    out.update(a=a, S_a=S[a])
    s_single = inv_lam(S[a]); out.update(sd_single_from_a=s_single * ua)
    if b in S and 0.03 < S[b] < 0.985:
        sb = inv_lam(S[b]) * 2 * ua                       # sd read from the coarser binade alone
        pred_a = lam(sb / ua)
        out.update(S_b=S[b], sd_from_b=sb, S_a_pred_single=pred_a, S_b_pred_single=lam(s_single / 2))
        R = S[a] / pred_a
        if R < 0.999:
            out.update(resid_factor=R, sd_resid=inv_lam(max(R, 0.02)) * ua if R > 0.02 else float('nan'))
            out['resid_ms_ratio'] = (out['sd_resid'] / sb) ** 2 if R > 0.02 else float('nan')
        else:
            out.update(resid_factor=R, sd_resid=0.0, resid_ms_ratio=0.0)
        ratio = np.log(S[a]) / np.log(S[b])
        f = lambda s: np.log(lam(s)) / np.log(lam(s / 2)) - ratio
        lo, hi = 0.30, 1.2
        if f(lo) > 0 and f(hi) < 0:
            s = brentq(f, lo, hi); N = np.log(S[a]) / np.log(lam(s))
            out.update(N_eff=float(N), sd_equal=s * ua, ms_total=float(N * (s * ua) ** 2))
    if 'ms_total' not in out:
        out['ms_total'] = float((s_single * ua) ** 2)
    return out


def _own_coarse(k, g):
    """Pristine contrast of binade k from the SAME tensor's coarsest binade that training cannot reach ([2^-4, 2^-3)):
    contrast = P(the two averaged parents differ by an odd number of steps) = (1 - lam(tau / spacing)) / 2 for a Gaussian
    parent difference of sd tau; tau from g[-4].  Falls back to the saturated value 0.5."""
    if k >= -4 or -4 not in g or not (0.02 < g[-4] < 0.499):
        return g.get(k, 0.5) if k >= -4 else 0.5
    tau = inv_lam(1 - 2 * g[-4]) * 2.0 ** (-4 - 7)
    return (1 - lam(tau / 2.0 ** (k - 7))) / 2


PRISTINE_L70 = {
    'own_coarse': _own_coarse,
    'half': lambda k, g: 0.5,
    # contrast of the file's own unmoved embedding rows (selected on [2^-8,2^-7), read on the others): sensitivity only
    'embedding_rows': lambda k, g: {-7: 0.491, -6: 0.478, -5: 0.454}.get(k, 0.5),
}


def run(hdir, fam, i):
    names, shapes, H = K.load(f'{hdir}/hist_{i}.npz')
    rows = []
    # gpt-oss: pristine contrast read from the same file's coarse attention binades (k = -3, -2), pooled per type
    pooled = {}
    for j, (nm, sh) in enumerate(zip(names, shapes)):
        m = re.search(r'layers\.(\d+)\.(.*)', nm)
        if not m or len(sh) != 2 or np.prod(sh) < 1e6 or 'expert' in nm or 'router' in nm:
            continue
        pooled.setdefault(m.group(2), []).append(j)
    prist_type = {}
    for kd, js in pooled.items():
        F = K.fold(H[js].sum(0))
        vals = [gamma(F, k) for k in (-3, -2)]
        vals = [v for v, n in vals if n > 3e5]
        prist_type[kd] = float(np.mean(vals)) if vals else float('nan')
    for kd, js in pooled.items():
        for j in js:
            if fam == 'L70':
                pr = PRISTINE_L70[os.environ.get('WF_PRISTINE', 'own_coarse')]
            else:
                p0 = prist_type[kd]
                pr = lambda k, g, p0=p0: p0
            r = analyse(K.fold(H[j]), pr)
            r.update(name=names[j], kind=kd, layer=int(re.search(r'layers\.(\d+)\.', names[j]).group(1)))
            rows.append(r)
    return rows, prist_type


if __name__ == '__main__':
    hdir, odir, fam = sys.argv[1:4]
    for i in sys.argv[4:]:
        rows, pt = run(hdir, fam, i)
        json.dump(dict(rows=rows, pristine_by_type=pt), open(f"{odir}/comb_{i}{os.environ.get('WF_SUFFIX', '')}.json", 'w'))
        med = lambda key, sel=None: float(np.nanmedian([r[key] for r in rows if key in r and (sel is None or sel(r))] or [np.nan]))
        acts = np.bincount([r['a'] + 10 for r in rows if 'a' in r], minlength=10)
        print(i, fam, len(rows), 'tensors; active binade counts (k=-10..-1)', acts.tolist(), '| pristine', {k: round(v, 4) for k, v in pt.items()})
        for kd in sorted(set(r['kind'] for r in rows)):
            s = lambda r, kd=kd: r['kind'] == kd
            print('   %-24s S_a %.3f S_b %.3f | single: sd_b %.2e pred S_a %.3f | N_eff %.2f sd_eq %.2e ms_tot %.2e | resid ms ratio %.2f sd_res %.2e' % (
                kd[:24], med('S_a', s), med('S_b', s), med('sd_from_b', s), med('S_a_pred_single', s), med('N_eff', s), med('sd_equal', s), med('ms_total', s), med('resid_ms_ratio', s), med('sd_resid', s)))
        print('   ALL median N_eff %.2f (IQR %.2f-%.2f)  resid ms ratio %.2f  ms_total %.3e' % (med('N_eff'), float(np.nanquantile([r['N_eff'] for r in rows if 'N_eff' in r] or [np.nan], .25)),
              float(np.nanquantile([r['N_eff'] for r in rows if 'N_eff' in r] or [np.nan], .75)), med('resid_ms_ratio'), med('ms_total')), flush=True)
