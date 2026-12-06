"""(c) G12 hub c6777c vs hub 7bb2db, deltas from the control, read on tokens that moved (top 10 % in either hub).
Also: same tokenizer in G31, so the pure-`large` G31 students give a reference on identical token ids."""
import json, numpy as np
import lexlib as L
from scipy.stats import rankdata

fp = L.load_fp("G12"); fq = L.load_fp("G31")
toks, text, spec = L.vocab("G12")
cat = L.categorize("G12")
V = 262144
live = ~spec[:V]
h1, h2 = L.fpvec(fp, "1332fa>c6777c"), L.fpvec(fp, "1332fa>7bb2db")
moved = live & ((h1 > 0.9) | (h2 > 0.9))
d = h1 - h2
idx = np.where(moved)[0]
o = idx[np.argsort(-d[idx])]
rep = {"n_moved": int(moved.sum()),
       "hub1_c6777c_over_hub2": L.show("G12", o[:80], d[o[:80]], 80),
       "hub2_7bb2db_over_hub1": L.show("G12", o[::-1][:80], -d[o[::-1][:80]], 80)}
# category means of the differential over moved tokens
rep["category_mean_diff_h1_minus_h2"] = {}
for cn, m in cat.items():
    mi = np.where(m & moved)[0]
    if len(mi) > 10:
        z = (d[mi].mean() - d[idx].mean()) / (d[idx].std() / np.sqrt(len(mi)))
        rep["category_mean_diff_h1_minus_h2"][cn] = dict(n=int(len(mi)), z=round(float(z), 1))
# G31 references on identical token ids
ref = {k: L.fpvec(fq, k) for k in ["f1321c>d3b383", "f1321c>fc7a68", "f1321c>379dbc", "f1321c>13b7fe"]}
g31mean = np.mean(list(ref.values()), 0)


def rs(a, b, m):
    return float(np.corrcoef(rankdata(a[m]), rankdata(b[m]))[0, 1])


rep["spearman_G31ref_vs_hubdiff(h2-h1)_live"] = {k: rs(v, h2 - h1, live) for k, v in ref.items()}
rep["spearman_G31ref_vs_hubdiff(h2-h1)_moved"] = {k: rs(v, h2 - h1, moved) for k, v in ref.items()}
k378, k0f2 = L.fpvec(fp, "1332fa>378bfb"), L.fpvec(fp, "1332fa>d0f25b")
rep["spearman_G31ref_vs_keydiff(d0f25b-378bfb)_live"] = {k: rs(v, k0f2 - k378, live) for k, v in ref.items()}
s1, s2 = L.fpvec(fp, "c6777c>378bfb"), L.fpvec(fp, "7bb2db>d0f25b")
rep["spearman_G31ref_vs_strictchain(7bb2db>d0f25b - c6777c>378bfb)_live"] = {k: rs(v, s2 - s1, live) for k, v in ref.items()}
# null: same statistic against differences of matched first steps of the other chains (hub2 chain minus hub1 chain)
nul = {}
for a, b in [("c6777c>7a7632", "7bb2db>b46506"), ("c6777c>910f15", "7bb2db>1b0600"), ("c6777c>ab8c9a", "7bb2db>cb47cd"), ("c6777c>a94957", "7bb2db>9082a3")]:
    nul[f"{b}-{a}"] = rs(ref["f1321c>d3b383"], L.fpvec(fp, b) - L.fpvec(fp, a), live)
rep["spearman_G31_d3b383_vs_matched_first_step_diffs(h2 chain - h1 chain)"] = nul
json.dump(rep, open(f"{L.R}/g12_hubs.json", "w"), indent=1)
for k, v in rep.items():
    print(k, ":", v if not isinstance(v, str) else v[:1500])
