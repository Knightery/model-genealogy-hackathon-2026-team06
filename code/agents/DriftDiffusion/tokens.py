"""Item 2: token estimator from Gram entries alone.

Law used:  MSD(stage) = sum over streams of k_capability * tokens_stream,
  MSD = pooled squared displacement per coordinate in ABSOLUTE units over the 2-D layer tensors
        = sum_t ||child-parent||_t^2 / sum_t numel_t          (Gram diagonal/off-diagonal entries only)
  k_capability = a per-token rate calibrated on the other labelled stages (leave-one-out).
AdamW reading: MSD = kappa * sum_t lr_t^2 (kappa<=1), i.e. the stage's count of optimizer steps times lr^2;
k = lr^2 * steps per counted Mtok, which depends on how many counted tokens an example of that capability holds.
Estimators compared (all leave-one-out):
  E0 one constant for every single-stream stage (capability-blind)
  E1 one constant per capability (math, IF, reasoning; agentic has one labelled stage)
  E2 same stream (teacher x capability) on the other G12 hub
  mix: k_mix = mean of the four capability rates (E1 table, agentic from the single O21 stage or from G31 by subtraction)
A9 uses its own constant (its absolute rate is 6x the others): cumulative saves, leave-one-out, exponent 2H from G31/A9.
"""
import sys, json, csv
sys.path.insert(0, "/home/ubuntu/studies/weight-genealogy-20261205/agents/DriftDiffusion")
from dd import *
OUT = P + "/results/DriftDiffusion"
F = {f: Fam(f) for f in ["G12", "G31", "O21", "L70", "A9"]}
st = stages()


def msd(fam, e, band="all"):
    X = F[fam]; S = X.band(band); a, b = X.idx[e[0]], X.idx[e[1]]
    d2 = X.G[S, a, a] + X.G[S, b, b] - 2 * X.G[S, a, b]
    return float(d2.sum() / X.numel[S].sum())


rows = []
for s in st:
    fam = s["family"]; e = (s["parent"], s["child"]); strm = s["streams"]
    lab = None if strm[0][2] is None else float(sum(x[2] for x in strm))
    if fam == "A9" and s["child"] in ("7bfc48", "627607"):
        lab = {"7bfc48": 200.0, "627607": 600.0}[s["child"]]   # per-stage increment (4 streams)
    caps = sorted({x[1] for x in strm}); tch = sorted({x[0] for x in strm})
    rows.append(dict(family=fam, parent=e[0], child=e[1], run=s["run"], teachers="+".join(tch), capability=caps[0] if len(caps) == 1 else "mix",
                     n_streams=len(strm), label_Mtok=lab, tier=("none" if lab is None else "public-key" if s["child"][:6] in PUBLIC else "inferred"),
                     msd_all=msd(fam, e, "all"), msd_q0=msd(fam, e, "q0"), msd_upper=msd(fam, e, "upper"), flip=F[fam].flip(e),
                     rel_r2=F[fam].r2(e)))

gm = lambda v: float(np.exp(np.mean(np.log(v))))
res = []
summary = {}
for band in ["all", "q0"]:
    key = "msd_" + band
    single = [r for r in rows if r["label_Mtok"] and r["n_streams"] == 1 and r["family"] != "A9"]
    rate = lambda r: r[key] / r["label_Mtok"]
    # --- E0 / E1 leave-one-out on single-stream stages
    for r in single:
        oth = [q for q in single if q is not r]
        k0 = gm([rate(q) for q in oth if q["capability"] != "agentic"]) if r["capability"] != "agentic" else gm([rate(q) for q in oth])
        res.append(dict(r, band=band, estimator="E0_one_constant", k=k0, pred_Mtok=r[key] / k0, n_cal=len(oth)))
        same = [q for q in oth if q["capability"] == r["capability"]]
        if same:
            k1 = gm([rate(q) for q in same])
            res.append(dict(r, band=band, estimator="E1_per_capability", k=k1, pred_Mtok=r[key] / k1, n_cal=len(same)))
        if r["family"] == "G12":
            tw = [q for q in oth if q["family"] == "G12" and q["capability"] == r["capability"] and q["teachers"] == r["teachers"]]
            k2 = rate(tw[0])
            res.append(dict(r, band=band, estimator="E2_same_stream_other_hub", k=k2, pred_Mtok=r[key] / k2, n_cal=1))
    # --- capability table (all single-stream stages) and mixes
    capk = {c: gm([rate(q) for q in single if q["capability"] == c]) for c in ["math", "IF", "reasoning", "agentic"]}
    capn = {c: sum(q["capability"] == c for q in single) for c in capk}
    kmix = float(np.mean(list(capk.values())))
    kmix_noag = float(np.mean([capk[c] for c in ["math", "IF", "reasoning"]]))
    mixes = [r for r in rows if r["label_Mtok"] and r["n_streams"] == 4 and r["family"] != "A9"]
    for r in mixes:
        res.append(dict(r, band=band, estimator="MIX_additive_capability_rates", k=kmix, pred_Mtok=r[key] / kmix, n_cal=len(single)))
        res.append(dict(r, band=band, estimator="MIX_if_agentic_were_ordinary", k=kmix_noag, pred_Mtok=r[key] / kmix_noag, n_cal=len(single)))
        oth = [q for q in mixes if q is not r and q["family"] == r["family"]]
        if oth:
            kf = gm([rate(q) for q in oth])
            res.append(dict(r, band=band, estimator="MIX_same_family_loo", k=kf, pred_Mtok=r[key] / kf, n_cal=len(oth)))
    g31 = [rate(q) for q in mixes if q["family"] == "G31"]
    k_ag_implied = {"G31": 4 * gm(g31) - capk["math"] - capk["IF"] - capk["reasoning"],
                    "G12_c6777c": 4 * rate([q for q in mixes if q["child"] == "c6777c"][0]) - capk["math"] - capk["IF"] - capk["reasoning"],
                    "G12_7bb2db": 4 * rate([q for q in mixes if q["child"] == "7bb2db"][0]) - capk["math"] - capk["IF"] - capk["reasoning"]}
    # --- A9: own constant, cumulative saves from the root, exponent 2H
    X = F["A9"]; ch = ["9bce30", "7bfc48", "627607"]; Tcum = [200.0, 400.0, 1000.0]
    R = [msd("A9", ("de732c", c), band) for c in ch]
    for twoH, nm in [(1.0, "A9_cumulative_linear"), (0.94, "A9_cumulative_2H=0.94")]:
        for i in range(3):
            k = gm([R[j] / Tcum[j] ** twoH for j in range(3) if j != i])
            res.append(dict(family="A9", parent="de732c", child=ch[i], run="cumulative from root", teachers=__import__("_private_tokens").A9_TEACHER, capability="mix", n_streams=4,
                            label_Mtok=Tcum[i], tier="inferred", band=band, estimator=nm, k=k, pred_Mtok=(R[i] / k) ** (1 / twoH), n_cal=2,
                            **{key: R[i]}))
    # --- unlisted stages: extrapolations at the agentic rate and at the ordinary rate (no label, not scored)
    for r in rows:
        if r["label_Mtok"] is None and r["family"] != "A9":
            res.append(dict(r, band=band, estimator="UNLISTED_at_agentic_rate", k=capk["agentic"], pred_Mtok=r[key] / capk["agentic"], n_cal=1))
            res.append(dict(r, band=band, estimator="UNLISTED_at_ordinary_rate", k=kmix_noag, pred_Mtok=r[key] / kmix_noag, n_cal=len(single) - 1))
    summary[band] = {"capability_rate_MSD_per_Mtok": capk, "n_stages_per_capability": capn, "k_mix_additive": kmix, "k_mix_without_agentic_excess": kmix_noag,
                     "agentic_rate_implied_by_mixes": k_ag_implied, "agentic_rate_direct_O21": capk["agentic"],
                     "single_stream_rates": [dict(family=q["family"], child=q["child"], teachers=q["teachers"], capability=q["capability"], tier=q["tier"], rate=rate(q)) for q in single],
                     "mix_rates": [dict(family=q["family"], child=q["child"], rate=rate(q)) for q in mixes] + [dict(family="A9", child=c, rate=R[i] / Tcum[i]) for i, c in enumerate(ch)]}

# errors and intervals: per estimator, multiplicative interval from the leave-one-out log residual SD
for r in res:
    r["log_err"] = float(np.log(r["pred_Mtok"] / r["label_Mtok"])) if r.get("label_Mtok") else None
    r["rel_err"] = float(r["pred_Mtok"] / r["label_Mtok"] - 1) if r.get("label_Mtok") else None
acc = {}
for band in ["all", "q0"]:
    for est in sorted({r["estimator"] for r in res}):
        rr = [r for r in res if r["estimator"] == est and r["band"] == band and r["log_err"] is not None]
        if not rr:
            continue
        sd = float(np.sqrt(np.mean([r["log_err"] ** 2 for r in rr])))
        for r in rr:
            r["lo_Mtok"] = r["pred_Mtok"] * np.exp(-1.96 * sd); r["hi_Mtok"] = r["pred_Mtok"] * np.exp(1.96 * sd)
            r["label_in_interval"] = bool(r["lo_Mtok"] <= r["label_Mtok"] <= r["hi_Mtok"])
        d = {}
        for tier in ["public-key", "inferred"]:
            q = [abs(r["rel_err"]) for r in rr if r["tier"] == tier]
            d[tier] = {"n": len(q), "median_abs_rel_err": float(np.median(q)) if q else None, "max_abs_rel_err": float(np.max(q)) if q else None}
        d["rms_log_err"] = sd; d["n"] = len(rr)
        acc[f"{band}/{est}"] = d
sd_ag = acc["all/E1_per_capability"]["rms_log_err"]
for r in res:
    if r["estimator"].startswith("UNLISTED"):
        r["lo_Mtok"] = r["pred_Mtok"] * np.exp(-1.96 * sd_ag); r["hi_Mtok"] = r["pred_Mtok"] * np.exp(1.96 * sd_ag)

# --- G12 first saves: fraction of the two-save run (stored deltas from the hub are restart-type for both saves)
fs = []
X = F["G12"]
for s in st:
    if s["family"] == "G12" and s["child"] in FIRST_SAVE:
        hub, c2, c1 = s["parent"], s["child"], FIRST_SAVE[s["child"]]
        f = msd("G12", (hub, c1)) / msd("G12", (hub, c2))
        lab = sum(x[2] for x in s["streams"])
        fs.append(dict(hub=hub, first_save=c1, second_save=c2, msd_ratio=f, tokens_if_constant_lr=f * lab,
                       tokens_if_linear_decay_to_zero=(1 - (1 - f) ** (1 / 3)) * lab,
                       tokens_if_cosine_to_zero=None))
# cosine: solve int_0^x f^2 / int_0^1 f^2 = ratio
xs = np.linspace(0, 1, 20001); f2 = (0.5 * (1 + np.cos(np.pi * xs))) ** 2; cum = np.cumsum(f2); cum /= cum[-1]
for d, s in zip(fs, [s for s in st if s["family"] == "G12" and s["child"] in FIRST_SAVE]):
    d["tokens_if_cosine_to_zero"] = float(xs[np.searchsorted(cum, d["msd_ratio"])] * sum(x[2] for x in s["streams"]))

cols = ["family", "parent", "child", "run", "teachers", "capability", "n_streams", "label_Mtok", "tier", "band", "estimator", "msd_all", "msd_q0", "flip",
        "k", "n_cal", "pred_Mtok", "lo_Mtok", "hi_Mtok", "rel_err", "label_in_interval"]
with open(OUT + "/token_estimates.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader()
    for r in res:
        w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
json.dump({"summary": summary, "accuracy": acc, "g12_first_saves": fs}, open(OUT + "/token_fit.json", "w"), indent=1)

for band in ["all", "q0"]:
    print("\n=== band", band, "rates (1e-11 per Mtok):", {k: round(v * 1e11, 2) for k, v in summary[band]["capability_rate_MSD_per_Mtok"].items()}, summary[band]["n_stages_per_capability"],
          "| mix additive", round(summary[band]["k_mix_additive"] * 1e11, 2), "| agentic implied", {k: round(v * 1e11, 1) for k, v in summary[band]["agentic_rate_implied_by_mixes"].items()})
    for q in summary[band]["single_stream_rates"]: print("   ", q["family"], q["child"], q["teachers"], q["capability"], q["tier"], round(q["rate"] * 1e11, 2))
    for q in summary[band]["mix_rates"]: print("    mix", q["family"], q["child"], round(q["rate"] * 1e11, 2))
for k, v in acc.items(): print(k, json.dumps(v))
print()
for r in res:
    if r["band"] == "all" and not r["estimator"].startswith("UNL") and r["estimator"] != "E0_one_constant":
        print(f"{r['family']} {r['parent'][:6]}>{r['child'][:6]} {r['teachers']:14s} {r['capability']:9s} {r['tier']:10s} {r['estimator']:30s} label {r['label_Mtok']:7.1f} pred {r['pred_Mtok']:7.1f} [{r['lo_Mtok']:.0f},{r['hi_Mtok']:.0f}] err {100*r['rel_err']:+.0f}%")
print()
for r in res:
    if r["band"] == "all" and r["estimator"].startswith("UNL"):
        print(f"{r['family']} {r['parent'][:6]}>{r['child'][:6]} {r['estimator']:28s} pred {r['pred_Mtok']:6.1f} [{r['lo_Mtok']:.1f},{r['hi_Mtok']:.1f}] flip {r['flip']:.2f}")
for d in fs: print(d)
