"""DoseLab step 2: fit D1-D5, score them, predict unlabeled stages (numpy only, inputs = stage_features.csv).

Outputs: results/DoseLab/fit.json, accuracy.csv, predictions.csv, discrimination.csv, transfer.csv
"""
import itertools
import json

import warnings
import numpy as np
import pandas as pd

P = "/home/ubuntu/studies/weight-genealogy-20261205"
warnings.filterwarnings("ignore", category=RuntimeWarning)  # shuffled-label refits can give b ~ 0
OUT = P + "/results/DoseLab"
rng = np.random.default_rng(20261205)
NPERM, NBOOT = 1000, 1000
CLASSES = np.array([50.0, 100.0, 250.0])

F = pd.read_csv(f"{OUT}/stage_features.csv")
ST = F[F.kind == "stage"].reset_index(drop=True)
LAB = ST[ST.label_total_Mtok.notna()].reset_index(drop=True)
FAMS = sorted(ST.family.unique())
RUNTYPES = ["fresh", "continue"]  # reference level: from_base
CAPS = ["IF", "reasoning", "math", "agentic"]  # reference level: mix


def logit(p):
    return np.log(p / (1 - p))


EST = {  # id -> (response transform, offset terms, row filter)
    "D1": (lambda d: np.log(d.D1_rel_step_up2d), "runtype", None),
    "D2": (lambda d: np.log(d.D2_rel_step_embed), "runtype", None),
    "D3": (lambda d: logit(d.D3_frac_changed_up2d), "runtype", None),
    "D4a": (lambda d: np.log(d.D4_rows_moved), "capability", None),
    "D4b": (lambda d: np.log(np.maximum(d.D4_new_rows, 1.0)), "capability", lambda d: d.D4_new_rows.notna()),
}


def design(d, terms):
    """columns: one per family (no intercept), then runtype or capability dummies."""
    cols = [(d.family == f).astype(float).values for f in FAMS]
    lv = RUNTYPES if terms == "runtype" else CAPS
    col = d.runtype if terms == "runtype" else d.capability
    cols += [(col == v).astype(float).values for v in lv]
    return np.column_stack(cols), FAMS + lv


def fit(X, lt, y):
    """y = X a + b lt. Returns (a, b). Unseen columns -> NaN coefficient."""
    seen = X.sum(0) > 0
    A = np.column_stack([X[:, seen], lt])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    a = np.full(X.shape[1], np.nan)
    a[seen] = coef[:-1]
    return a, coef[-1]


def invert(X, y, a, b, nfam):
    """log T = (y - X a)/b; an unseen family offset -> mean of fitted family offsets; unseen other level -> 0."""
    a = a.copy()
    fam = a[:nfam]
    fam[np.isnan(fam)] = np.nanmean(fam)
    a[nfam:][np.isnan(a[nfam:])] = 0.0
    a[:nfam] = fam
    return (y - X @ a) / b


def per_stream_class(T, ns):
    ps = T / ns
    return CLASSES[np.argmin(np.abs(np.log(ps)[:, None] - np.log(CLASSES)[None]), 1)]


def loso(eid, lab, lt_total):
    tf, terms, filt = EST[eid]
    d = lab if filt is None else lab[filt(lab).values]
    idx = d.index.values
    X, _ = design(d, terms)
    y = tf(d).values
    lt = np.log(lt_total[idx])
    pred = np.full(len(lab), np.nan)
    for i in range(len(d)):
        tr = np.arange(len(d)) != i
        a, b = fit(X[tr], lt[tr], y[tr])
        pred[idx[i]] = invert(X[i:i + 1], y[i:i + 1], a, b, len(FAMS))[0]
    return pred  # log total tokens


def scores(pred, lab, T, ps):
    """per tier: class k/n, median rel. error over rows with a prediction."""
    out = {}
    T_hat = np.exp(pred)
    cls_true = CLASSES[np.argmin(np.abs(np.log(ps)[:, None] - np.log(CLASSES)[None]), 1)]
    in_set = np.min(np.abs(np.log(ps)[:, None] - np.log(CLASSES)[None]), 1) < 0.05  # 150 increment excluded
    for tier in ("public-key", "inferred", "all"):
        m = np.isfinite(pred) & ((lab.label_tier == tier).values if tier != "all" else True)
        mc = m & in_set
        cp = per_stream_class(T_hat[mc], lab.n_streams.values[mc]) if mc.any() else np.array([])
        out[tier] = dict(n=int(m.sum()), class_k=int((cp == cls_true[mc]).sum()), class_n=int(mc.sum()),
                         medRE=float(np.median(np.abs(T_hat[m] - T[m]) / T[m])) if m.any() else np.nan)
    return out


ps0 = LAB.label_per_stream_Mtok.values.astype(float)
ns = LAB.n_streams.values.astype(float)
T0 = ps0 * ns
SUBSETS = [c for k in range(1, 6) for c in itertools.combinations(EST, k)]


def all_preds(T):
    return {e: loso(e, LAB, T) for e in EST}


def combos(P_):
    out = {}
    for c in SUBSETS:
        M = np.column_stack([P_[e] for e in c])
        with np.errstate(all="ignore"):
            out["+".join(c)] = np.nanmean(M, 1)
    return out


def best_combo(P_, T):
    C = combos(P_)
    med = {k: np.nanmedian(np.abs(np.exp(v) - T) / T) for k, v in C.items()}
    k = min(med, key=med.get)
    return k, C[k]


# ---------- observed LOSO ----------
P0 = all_preds(T0)
bk, bpred = best_combo(P0, T0)
P0["best=" + bk] = bpred
P0["all5"] = combos(P0)["D1+D2+D3+D4a+D4b"]
obs = {e: scores(p, LAB, T0, ps0) for e, p in P0.items()}
LO = LAB[["family", "parent", "child", "runtype", "capability", "n_streams", "label_per_stream_Mtok", "label_tier"]].copy()
for e, p in P0.items():
    LO[e + "_per_stream_Mtok"] = np.exp(p) / ns
LO.to_csv(f"{OUT}/loso_predictions.csv", index=False)

# ---------- shuffled-label null (shuffle per-stream dose across labeled rows; stream counts stay) ----------
null = {e: {t: {"acc": [], "med": []} for t in ("public-key", "inferred", "all")} for e in list(EST) + ["best", "all5"]}
for _ in range(NPERM):
    ps = rng.permutation(ps0)
    T = ps * ns
    Pn = all_preds(T)
    Pn["best"] = best_combo(Pn, T)[1]  # the null also picks its best subset
    Pn["all5"] = combos(Pn)["D1+D2+D3+D4a+D4b"]
    for e, p in Pn.items():
        s = scores(p, LAB, T, ps)
        for t, v in s.items():
            null[e][t]["acc"].append(v["class_k"] / v["class_n"] if v["class_n"] else np.nan)
            null[e][t]["med"].append(v["medRE"])

# ---------- public-only fit: y = a + b log T on the public-key labeled rows ----------
PUB = LAB[LAB.label_tier == "public-key"]
pub_fit, pub_rows = {}, []
for e, (tf, terms, filt) in EST.items():
    d = PUB if filt is None else PUB[filt(PUB).values]
    y, lt = tf(d).values, np.log(d.label_total_Mtok.values)
    if len(np.unique(lt)) < 2:
        pub_fit[e] = {"a": None, "b": None, "n": len(d), "note": "b not identifiable: one dose value among public rows"}
        continue
    b, a = np.polyfit(lt, y, 1)
    pub_fit[e] = {"a": a, "b": b, "n": len(d), "rows": list(d.child)}
    dd = LAB if filt is None else LAB[filt(LAB).values]
    pub_rows.append((e, dd.index.values, (tf(dd).values - a) / b))
pub_scores = {}
for e, idx, lp in pub_rows:
    p = np.full(len(LAB), np.nan)
    p[idx] = lp
    pub_scores[e] = scores(p, LAB, T0, ps0)

# ---------- accuracy.csv ----------
rows = []
for e, s in obs.items():
    key = "best" if e.startswith("best=") else e
    for t, v in s.items():
        na, nm = np.array(null[key][t]["acc"], float), np.array(null[key][t]["med"], float)
        acc = v["class_k"] / v["class_n"] if v["class_n"] else np.nan
        rows.append(dict(estimator=e, fit="LOSO, all 22 labeled rows (family+runtype/capability offsets)", tier=t,
                         n_rows=v["n"], class_k=v["class_k"], class_n=v["class_n"], class_acc=acc, medRE=v["medRE"],
                         null_class_acc_mean=np.nanmean(na), null_class_acc_p95=np.nanpercentile(na, 95),
                         p_class_acc=float(np.mean(na >= acc - 1e-12)) if np.isfinite(acc) else np.nan,
                         null_medRE_median=np.nanmedian(nm), null_medRE_p5=np.nanpercentile(nm, 5),
                         p_medRE=float(np.mean(nm <= v["medRE"] + 1e-12)) if np.isfinite(v["medRE"]) else np.nan))
for e, s in pub_scores.items():
    for t, v in s.items():
        rows.append(dict(estimator=e, fit="public-key rows only, y = a + b log T (no offsets; in-sample on public rows)",
                         tier=t, n_rows=v["n"], class_k=v["class_k"], class_n=v["class_n"],
                         class_acc=v["class_k"] / v["class_n"] if v["class_n"] else np.nan, medRE=v["medRE"]))
ACC = pd.DataFrame(rows)
ACC.to_csv(f"{OUT}/accuracy.csv", index=False)

# ---------- full fits + bootstrap ----------
def full_fit(e, d, lt):
    tf, terms, filt = EST[e]
    if filt is not None:
        keep = filt(d).values
        d, lt = d[keep], lt[keep]
    X, names = design(d, terms)
    a, b = fit(X, lt, tf(d).values)
    return a, b, names


FIT = {}
for e in EST:
    a, b, names = full_fit(e, LAB, np.log(T0))
    bs_b, bs_a = [], []
    for _ in range(NBOOT):
        i = rng.integers(0, len(LAB), len(LAB))
        d = LAB.iloc[i].reset_index(drop=True)
        aa, bb, _ = full_fit(e, d, np.log(T0[i]))
        bs_b.append(bb)
        bs_a.append(aa)
    bs_b, bs_a = np.array(bs_b), np.array(bs_a)
    FIT[e] = {"b": b, "b_ci95": list(np.nanpercentile(bs_b, [2.5, 97.5])),
              "offsets": {n: (None if np.isnan(v) else v) for n, v in zip(names, a)},
              "offsets_ci95": {n: list(np.nanpercentile(bs_a[:, k], [2.5, 97.5])) for k, n in enumerate(names)},
              "n_rows": int(len(LAB) if EST[e][2] is None else EST[e][2](LAB).sum()),
              "reference_level": "from_base" if EST[e][1] == "runtype" else "mix"}

# ---------- per-family slopes (Q3) ----------
fam_slopes = {}
for e in ("D1", "D2", "D3"):
    tf = EST[e][0]
    fam_slopes[e] = {}
    for f in FAMS:
        d = LAB[LAB.family == f]
        X, _ = design(d, "runtype")
        lt = np.log(d.label_total_Mtok.values)
        Xs = X[:, len(FAMS):]
        Xs = Xs[:, Xs.sum(0) > 0]
        A = np.column_stack([np.ones(len(d)), Xs, lt])
        if np.linalg.matrix_rank(A) < A.shape[1] or len(d) <= A.shape[1]:
            # no within-family dose contrast beyond the runtype offsets
            fam_slopes[e][f] = {"b": None, "n": len(d), "note": "slope not identifiable within family"}
            continue
        coef, *_ = np.linalg.lstsq(A, tf(d).values, rcond=None)
        fam_slopes[e][f] = {"b": coef[-1], "n": len(d), "df_resid": int(len(d) - A.shape[1])}

# leave-one-family-out with one calibration row (offset only)
trans = []
for e in EST:
    tf, terms, filt = EST[e]
    d = LAB if filt is None else LAB[filt(LAB).values]
    X, names = design(d, terms)
    y, lt = tf(d).values, np.log(d.label_total_Mtok.values)
    for f in d.family.unique():
        fi = np.where(d.family.values == f)[0]
        if len(fi) < 2:
            continue
        tr = d.family.values != f
        a, b = fit(X[tr], lt[tr], y[tr])
        a2 = a.copy()
        a2[len(FAMS):][np.isnan(a2[len(FAMS):])] = 0
        nonfam = X[:, len(FAMS):] @ a2[len(FAMS):]
        for c in fi:
            off = y[c] - nonfam[c] - b * lt[c]
            for j in fi:
                if j == c:
                    continue
                lp = (y[j] - nonfam[j] - off) / b
                T = d.label_total_Mtok.values[j]
                trans.append(dict(estimator=e, family=f, calib=d.child.values[c], target=d.child.values[j],
                                  tier=d.label_tier.values[j], true_total=T, pred_total=np.exp(lp),
                                  rel_err=abs(np.exp(lp) - T) / T, b_other_families=b))
TR = pd.DataFrame(trans)
TR.to_csv(f"{OUT}/transfer.csv", index=False)

# ---------- discrimination (Q2) on LOSO predictions ----------
disc = []
for e, p in P0.items():
    psh = np.exp(p) / ns
    for name, lo, hi, sel in (("96.2 vs 100", 96.227, 100.0, lambda x: np.isin(x, [96.227, 100.0]) & (ns == 1)),
                              ("50 vs 100", 50.0, 100.0, lambda x: np.isin(x, [50.0, 96.227, 100.0])),
                              ("100 vs 250", 100.0, 250.0, lambda x: np.isin(x, [96.227, 100.0, 250.0]))):
        m = sel(ps0) & np.isfinite(p)
        thr = np.sqrt(lo * hi)
        truth_hi = ps0[m] >= thr if name != "96.2 vs 100" else ps0[m] > 98
        k = int(((psh[m] >= thr) == truth_hi).sum())
        for t in ("public-key", "inferred"):
            mt = m & (LAB.label_tier.values == t)
            kt = int(((psh[mt] >= thr) == ((ps0[mt] >= thr) if name != "96.2 vs 100" else ps0[mt] > 98)).sum())
            disc.append(dict(estimator=e, contrast=name, tier=t, k=kt, n=int(mt.sum())))
        disc.append(dict(estimator=e, contrast=name, tier="all", k=k, n=int(m.sum()),
                         n_low=int((~truth_hi).sum()), n_high=int(truth_hi.sum()),
                         loso_sd_log_tokens=float(np.nanstd(p - np.log(T0), ddof=1)),
                         gap_log_tokens=float(np.log(hi / lo))))
DISC = pd.DataFrame(disc)
DISC.to_csv(f"{OUT}/discrimination.csv", index=False)

# ---------- predictions for unlabeled stages ----------
UNL = F[(F.kind == "g12_first_save") | ((F.kind == "stage") & F.label_total_Mtok.isna())].reset_index(drop=True)
pred = pd.DataFrame({"kind": UNL.kind, "family": UNL.family, "parent": UNL.parent, "child": UNL.child,
                     "runtype": UNL.runtype, "capability": UNL.capability, "n_streams": UNL.n_streams})
LP = {}
for e, (tf, terms, filt) in EST.items():
    a, b, _ = full_fit(e, LAB, np.log(T0))
    X, _ = design(UNL, terms)
    lp = invert(X, tf(UNL).values, a, b, len(FAMS))
    if filt is not None:
        lp[~filt(UNL).values] = np.nan
    LP[e] = lp
    pred[e + "_Mtok"] = np.exp(lp) / UNL.n_streams.values
best_set = bk.split("+")
pred["best_Mtok"] = np.exp(np.nanmean(np.column_stack([LP[e] for e in best_set]), 1)) / UNL.n_streams.values
pred["best_class"] = per_stream_class(pred.best_Mtok.values * 1.0, np.ones(len(pred)))

# D5: within-run exponent from the A9 chain (cumulative from de732c at 50/100/250 per stream)
C = F[F.kind == "d5_chain"]
A9c = C[C.family == "A9"]
lt9 = np.log(A9c.label_total_Mtok.values)
b_within = {}
for col, nm in (("D1_rel_step_up2d", "norm_up2d"), ("D2_rel_step_embed", "norm_embed"), ("D4_rows_moved", "rows")):
    b_within[nm] = float(np.polyfit(lt9, np.log(A9c[col].values), 1)[0])
a9_ratios = {"cum_norm_up2d": list(A9c.D1_rel_step_up2d.values / A9c.D1_rel_step_up2d.values[0]),
             "cum_norm_embed": list(A9c.D2_rel_step_embed.values / A9c.D2_rel_step_embed.values[0]),
             "cum_rows": list(A9c.D4_rows_moved.values / A9c.D4_rows_moved.values[0]),
             "dose_ratio_label": [1, 2, 5],
             "predicted_norm_ratio_with_D1_b": [1, 2 ** FIT["D1"]["b"], 5 ** FIT["D1"]["b"]],
             "implied_dose_ratio_with_D1_b": list((A9c.D1_rel_step_up2d.values / A9c.D1_rel_step_up2d.values[0])
                                                  ** (1 / FIT["D1"]["b"])),
             "predicted_rows_ratio_with_D4a_beta": [1, 2 ** FIT["D4a"]["b"], 5 ** FIT["D4a"]["b"]]}
# D5 scored on the only labeled chain (A9, inferred labels): cumulative per-stream dose at saves 2 and 3 from save 1
# (50 per stream) and the cumulative ratio, with the cross-run exponent b of D1 / D2 / D4a (not the A9-fitted one).
d5rows = []
for nm, col, bb in (("D5 norm up2d, b of D1", "D1_rel_step_up2d", FIT["D1"]["b"]),
                    ("D5 norm embed, b of D2", "D2_rel_step_embed", FIT["D2"]["b"]),
                    ("D5 rows, beta of D4a", "D4_rows_moved", FIT["D4a"]["b"])):
    r = A9c[col].values / A9c[col].values[0]
    est = 50.0 * r[1:] ** (1 / bb)
    true = np.array([100.0, 250.0])
    cp = per_stream_class(est, np.ones(2))
    d5rows.append(dict(estimator=nm, fit="D5 ratio (n2/n1)^b on the A9 chain 50>100>250 (no public-key chain exists)",
                       tier="inferred", n_rows=2, class_k=int((cp == true).sum()), class_n=2,
                       class_acc=float((cp == true).mean()), medRE=float(np.median(np.abs(est - true) / true))))
    d5rows.append(dict(estimator=nm, fit=d5rows[-1]["fit"], tier="public-key", n_rows=0, class_k=0, class_n=0))
ACC = pd.concat([ACC, pd.DataFrame(d5rows)], ignore_index=True)
ACC.to_csv(f"{OUT}/accuracy.csv", index=False)
print(pd.DataFrame(d5rows).round(3).to_string())

# G12 first saves: n1 = n2 * (cum1/cum2)^(1/b)
fs = UNL.kind.values == "g12_first_save"
F1 = F[F.kind == "g12_first_save"].set_index("child")
second_dose = {r.child: next(x for x in json.load(open(f"{P}/results/Main/stages_best.json")) if x["child"] == r.D5_second_save)["streams"][0][2]
               for r in F1.reset_index().itertuples()}
for nm, col, bb in (("D5_norm_bD1", "D5_norm_ratio", FIT["D1"]["b"]), ("D5_norm_bA9", "D5_norm_ratio", b_within["norm_up2d"]),
                    ("D5_embed_bD2", "D5_embed_ratio", FIT["D2"]["b"]), ("D5_rows_bD4a", "D5_rows_ratio", FIT["D4a"]["b"])):
    v = np.full(len(UNL), np.nan)
    for i in np.where(fs)[0]:
        c = UNL.child[i]
        v[i] = second_dose[c] * F1.loc[c, col] ** (-1 / bb)
    pred[nm + "_Mtok"] = v
# D5 for null runs with two saves: implied dose ratio second/first segment, cumulative
null_runs = {}
for fam in ("G31", "O21"):
    d = C[C.family == fam]
    for r0 in d.parent.unique():
        x = d[d.parent == r0]
        rn = x.D1_rel_step_up2d.values[1] / x.D1_rel_step_up2d.values[0]
        rr = x.D4_rows_moved.values[1] / x.D4_rows_moved.values[0]
        null_runs[f"{fam}:{r0}>{x.child.values[0]}>{x.child.values[1]}"] = {
            "cum_norm_ratio": rn, "cum_rows_ratio": rr,
            "implied_cum_dose_ratio_bA9": rn ** (1 / b_within["norm_up2d"]),
            "implied_cum_dose_ratio_bD1": rn ** (1 / FIT["D1"]["b"])}
pred.to_csv(f"{OUT}/predictions.csv", index=False)

json.dump({"labels": "public-key rows = child is a public student (exact); all other labeled rows inferred from "
                     "weights + public keys (results/Main/stages_best.json)",
           "n_labeled": int(len(LAB)), "n_public_key_labeled": int((LAB.label_tier == "public-key").sum()),
           "model": "feature = a_family + a_runtype|capability + b * log(total stage Mtok); runtype ref from_base, "
                    "capability ref mix; bootstrap = rows resampled with replacement",
           "fit_all_labeled": FIT, "fit_public_only": pub_fit, "per_family_slopes": fam_slopes,
           "best_combination": bk, "D5": {"b_within_A9_chain": b_within, "A9_chain": a9_ratios,
                                          "null_runs_two_saves": null_runs},
           "nperm": NPERM, "nboot": NBOOT},
          open(f"{OUT}/fit.json", "w"), indent=1, default=float)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(ACC.round(3).to_string())
print(DISC[DISC.tier == "all"].round(3).to_string())
print(TR.groupby(["estimator", "family"]).rel_err.median().unstack().round(3))
print(pred.round(1).to_string())
print(json.dumps({e: (FIT[e]["b"], FIT[e]["b_ci95"]) for e in FIT}, default=float))
print(json.dumps(fam_slopes, default=float))
print(json.dumps(pub_fit, default=float))
print(json.dumps({"b_within": b_within, "A9": a9_ratios, "null": null_runs}, default=float))
print("best", bk)
