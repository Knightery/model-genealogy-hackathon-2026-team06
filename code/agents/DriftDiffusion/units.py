"""Which normalisation makes the per-token rate transfer across families: absolute MSD per coordinate or the relative step?"""
import sys, json
sys.path.insert(0, "/home/ubuntu/studies/weight-genealogy-20261205/agents/DriftDiffusion")
from dd import *
OUT = P + "/results/DriftDiffusion"
F = {f: Fam(f) for f in ["G12", "O21", "L70"]}
rows = []
for s in stages():
    if s["family"] not in F or len(s["streams"]) != 1 or s["streams"][0][2] is None: continue
    X = F[s["family"]]; e = (s["parent"], s["child"]); S = X.band("all"); a, b = X.idx[e[0]], X.idx[e[1]]
    d2 = X.G[S, a, a] + X.G[S, b, b] - 2 * X.G[S, a, b]
    T = s["streams"][0][2]
    rows.append(dict(fam=s["family"], cap=s["streams"][0][1], t=s["streams"][0][0], abs=d2.sum() / X.numel[S].sum() / T, rel=X.r2(e) / T,
                     relpooled=d2.sum() / X.base2[S].sum() / T))
out = {}
for unit in ["abs", "rel", "relpooled"]:
    errs = []; xf = []
    for r in rows:
        if r["cap"] == "agentic": continue
        oth = [q[unit] for q in rows if q is not r and q["cap"] == r["cap"]]
        errs.append(np.log(r[unit] / np.exp(np.mean(np.log(oth)))))
        othx = [q[unit] for q in rows if q["fam"] != r["fam"] and q["cap"] == r["cap"]]
        if othx: xf.append(np.log(r[unit] / np.exp(np.mean(np.log(othx)))))
    out[unit] = dict(loo_rms_log_err=float(np.sqrt(np.mean(np.square(errs)))), n=len(errs),
                     cross_family_only_rms_log_err=float(np.sqrt(np.mean(np.square(xf)))), n_cross=len(xf))
    print(unit, out[unit])
# same stream in two families: ergo IF (G12 x2, O21)
e = [r for r in rows if r["t"] == "ergo" and r["cap"] == "IF"]
out["ergo_IF_three_stages"] = [dict(fam=r["fam"], abs=r["abs"], rel=r["rel"]) for r in e]
print(out["ergo_IF_three_stages"])
json.dump(out, open(OUT + "/units_check.json", "w"), indent=1, default=float)
