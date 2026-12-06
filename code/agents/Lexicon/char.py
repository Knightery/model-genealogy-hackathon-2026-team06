"""Characterise per-token row deltas: floor, tail, normalisation, top tokens. python char.py FAM [kind]"""
import sys, json, numpy as np
from scipy.stats import spearmanr
import lexlib as L

fam = sys.argv[1]
kind = sys.argv[2] if len(sys.argv) > 2 else "embed"
fp = L.load_fp(fam, kind)
keys = [k for k in fp.files if ">" in k]
toks, text, spec = L.vocab(fam)
out = {}
for k in keys:
    a, b = k.split(">")
    l2, nchg, rad, ulp = fp[k]
    V = l2.shape[0]
    pn = fp[f"norm_{a}"][:V]
    q = np.quantile(l2, [0, .01, .1, .5, .9, .99, .999, 1])
    med = q[3]
    live = pn > 0
    rs = spearmanr(l2[live][::7], pn[live][::7])[0]
    rel = rad[live] / pn[live]
    top = np.argsort(-l2)[:30]
    D = None
    out[k] = dict(q=q.tolist(), frac_unchanged=float((nchg == 0).mean()), mean_nchg=float(nchg.mean()),
                  spearman_l2_vs_rownorm=float(rs), radial_over_norm_median=float(np.median(rel)),
                  radial_frac_negative=float((rad[live] < 0).mean()),
                  tail_top01pct_over_median=float(np.sort(l2)[-max(1, V // 1000):].mean() / max(med, 1e-30)),
                  top_tokens=L.show(fam, top, l2[top] / max(med, 1e-30), 30))
    print(f"{k:16s} q50 {med:.2e} q99/q50 {q[5]/med:6.1f} max/q50 {q[7]/med:7.1f} unch {out[k]['frac_unchanged']:.3f} "
          f"nchg {nchg.mean():7.1f} rho(l2,|row|) {rs:+.2f} rad/|row| {np.median(rel):+.2e} neg {out[k]['radial_frac_negative']:.2f}")
    print("    top:", out[k]["top_tokens"][:600])
json.dump(out, open(f"{L.R}/char_{fam}_{kind}.json", "w"), indent=1)
