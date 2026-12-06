"""Score E3-E6 against truth (T3, T4, E3 rows) and merge with untied.json into summary.json. Runs locally on pulled results."""
import json, sys, os
import numpy as np
from scipy.stats import rankdata

R = sys.argv[1] if len(sys.argv) > 1 else "results/Solo"
rng = np.random.default_rng(0)
NULL = 200
F50, F250 = "fc7a68f0c333419bad1899a077b74179", "d3b3835d3dc148b9a89afae76e9b559a"


def auc(s, l):
    s = np.asarray(s, float); l = np.asarray(l, bool); r = rankdata(s); n1 = l.sum(); n0 = len(l) - n1
    return float((r[l].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spear(a, b):
    ra = rankdata(a); rb = rankdata(b); ra -= ra.mean(); rb -= rb.mean()
    return float((ra * rb).sum() / np.sqrt((ra * ra).sum() * (rb * rb).sum()))


def ba(x, y, s, th):
    p = s * x > th
    return 0.5 * (p[y].mean() + (~p[~y]).mean())


def fit(x, y):
    best = (-1, 1, 0)
    xs = np.sort(np.unique(x)); cand = np.concatenate([[xs[0] - 1], (xs[1:] + xs[:-1]) / 2, [xs[-1] + 1]])
    for s in (1, -1):
        for c in cand:
            b = ba(x, y, s, s * c)
            if b > best[0]:
                best = (b, s, s * c)
    return best[1], best[2]


T = {f: json.load(open(f"{R}/tied_{f}.json")) for f in ("G12", "G31")}
rows = {}


def feat_ck(f, fn):
    d = T[f]; ck = [d["ctrl"]] + d["students"]
    return np.array([fn(d, m) for m in ck]), np.array([False] + [True] * len(d["students"]))


def t4(name, fn):
    for tr, te in (("G31", "G12"), ("G12", "G31")):
        xa, ya = feat_ck(tr, fn); xb, yb = feat_ck(te, fn)
        if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
            continue
        s, th = fit(xa, ya)
        v = ba(xb, yb, s, th)
        nl = [ba(xb, rng.permutation(yb), s, th) for _ in range(NULL)]
        rows[f"{name}|T4|{te}"] = dict(metric=f"balanced accuracy, threshold fit on {tr}", value=float(v),
                                       null_mean=float(np.mean(nl)), null_sd=float(np.std(nl)), n=int(len(yb)),
                                       auc_within=auc(xb, yb), control_rank_note="1 control vs %d students" % (len(yb) - 1))


# E4: per checkpoint = mean over tensors of each feature
E4F = ["low1zero", "low2zero", "low3zero", "repeated"]
for k, fn in enumerate(E4F):
    t4(f"E4.{fn}", lambda d, m, k=k: np.mean([v[k] for v in d["E4"][m].values()]))
    d = T["G31"]; names = [n for n in d["names"] if d["step"][F50][n] > 0 or d["step"][F250][n] > 0]
    vals, nulls = [], np.zeros(NULL)
    for m in (F50, F250):
        x = np.array([d["E4"][m][n][k] for n in names]); y = np.array([d["step"][m][n] for n in names])
        vals.append(spear(x, y))
        for j in range(NULL):
            nulls[j] += spear(x, rng.permutation(y)) / 2
    rows[f"E4.{fn}|T3|G31"] = dict(metric="Spearman over tensors vs relative step (mean of fc7a68, d3b383)",
                                   value=float(np.mean(vals)), per_student=vals, null_mean=float(nulls.mean()),
                                   null_sd=float(nulls.std()), n=len(names))

# E5
E5F = ["stable_rank", "s1_s32", "s1_s64"]
d = T["G31"]
for k, fn in enumerate(E5F):
    t4(f"E5.{fn}", lambda d, m, k=k: np.mean([v[k] for v in d["E5"][m].values()]))
seq = []
for n in d["svd_names"]:
    for k in range(3):
        seq.append([d["E5"][m][n][k] for m in (d["ctrl"], F50, F250)])
seq = np.array(seq)


def mono(a):
    return int(np.sum((np.diff(a, axis=1) > 0).all(1) | (np.diff(a, axis=1) < 0).all(1)))


k = mono(seq)
nl = [mono(np.stack([rng.permutation(r) for r in seq])) for _ in range(NULL)]
rows["E5|T3|G31"] = dict(metric="tensor x feature triples ordered control<50M<250M or reverse (chance 1/3)",
                         value=k, frac=k / len(seq), null_mean=float(np.mean(nl)), null_sd=float(np.std(nl)),
                         n=len(seq), chance=len(seq) / 3)

# E6: mean over common types of log roughness
common = set.intersection(*[set(T[f]["E6"][m]) for f in T for m in [T[f]["ctrl"]] + T[f]["students"]])
t4("E6", lambda d, m: np.mean([np.log(d["E6"][m][t]) for t in common]))
rows["E6|types"] = sorted(common)

# E3
for f in ("G12", "G31"):
    z = np.load(f"{R}/tied_{f}.npz")
    st = [m[:6] for m in T[f]["students"]]
    us = [m for m in st if 0 < z[f"E3l_{m}"].sum() < len(z[f"E3l_{m}"])]
    a = [auc(z[f"E3s_{m}"], z[f"E3l_{m}"]) for m in us]
    nulls = np.zeros(NULL)
    for m in us:
        s, l = z[f"E3s_{m}"], z[f"E3l_{m}"]
        for j in range(NULL):
            nulls[j] += auc(s, rng.permutation(l)) / len(us)
    rows[f"E3|rows-vs-control|{f}"] = dict(metric="AUC (mean over students)", value=float(np.mean(a)) if a else None,
                                          per_student=dict(zip(us, a)), null_mean=float(nulls.mean()),
                                          null_sd=float(nulls.std()), n=len(us),
                                          excluded_all_or_none_changed=[m for m in st if m not in us])

U = json.load(open(f"{R}/untied.json"))
for kk, v in U["rows"].items():
    e, f = kk.split("|")
    rows[f"{e}|{v['truth']}|{f}"] = v
out = dict(rows=rows, untied_truth=U["truth"], a9_prediction=U["a9_prediction"])
json.dump(out, open(f"{R}/summary.json", "w"), indent=1)
for kk, v in rows.items():
    if isinstance(v, dict):
        z = (v["value"] - v["null_mean"]) / v["null_sd"] if v.get("value") is not None and v["null_sd"] > 0 else float("nan")
        print(f"{kk:32s} {v['value']!s:.6} null {v['null_mean']:.3f}+-{v['null_sd']:.3f} n={v['n']} z={z:.1f}")
