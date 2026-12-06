"""Item 4: teacher versus capability in the direction of a stage (G12: two hubs x {ergo, maverick} x {IF, reasoning}).

Model on stages that share a parent:  cos(e,f) = a0 + aT[teacher(e)] * same_teacher + aC * same_capability
(fit per band on the 12 within-hub pairs; aT is per teacher because ergo and maverick differ 4-fold).
Prediction for the 16 cross-hub pairs: lambda * (a0 + aT same_teacher + aC same_capability), lambda fitted on the 12
cross-hub pairs that are not the same stream; the 4 same-stream pairs are the test (additive model: lambda*(a0+aT+aC)).
Classifier: nearest labelled reference by cosine, one reference per class, leave one out.
"""
import sys, json, itertools
sys.path.insert(0, "/home/ubuntu/studies/weight-genealogy-20261205/agents/DriftDiffusion")
from dd import *
OUT = P + "/results/DriftDiffusion"
X = Fam("G12"); st = [s for s in stages() if s["family"] == "G12" and s["run"] != "from base"]
E = [dict(e=(s["parent"], s["child"]), t=s["streams"][0][0], c=s["streams"][0][1], hub=None, public=s["child"] in PUBLIC) for s in st]
par = {s["child"]: s["parent"] for s in st}
for d in E:
    p = d["e"][0]
    while p in par: p = par[p]
    d["hub"] = p
first = [d for d in E if d["t"] != "UNLISTED"]; unl = [d for d in E if d["t"] == "UNLISTED"]
rng = np.random.default_rng(1)
BND = ["all", "lower", "upper", "q0", "q1", "q2", "q3"]


def cosmat(edges, band, idx=None):
    S = np.where(X.band(band))[0] if idx is None else idx
    n = len(edges); M = np.zeros((n, n))
    def ip(e, f):
        a, b = X.idx[e[0]], X.idx[e[1]]; c, d = X.idx[f[0]], X.idx[f[1]]
        G = X.G[S]
        return float(((G[:, b, d] - G[:, b, c] - G[:, a, d] + G[:, a, c]) / X.base2[S]).mean())
    for i in range(n):
        for j in range(i, n):
            M[i, j] = M[j, i] = ip(edges[i]["e"], edges[j]["e"])
    d = np.sqrt(np.diag(M))
    return M / d[:, None] / d[None, :]


def design(pairs):
    A = []; 
    for a, b in pairs:
        sT = a["t"] == b["t"]; sC = a["c"] == b["c"]
        A.append([1.0, float(sT and a["t"] == "ergo"), float(sT and a["t"] == "maverick"), float(sC)])
    return np.array(A)


def analyse(band, idx=None):
    C = cosmat(first, band, idx)
    within = [(i, j) for i in range(8) for j in range(i + 1, 8) if first[i]["hub"] == first[j]["hub"]]
    cross = [(i, j) for i in range(8) for j in range(i + 1, 8) if first[i]["hub"] != first[j]["hub"]]
    A = design([(first[i], first[j]) for i, j in within]); y = np.array([C[i, j] for i, j in within])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    same_stream = [(i, j) for i, j in cross if first[i]["t"] == first[j]["t"] and first[i]["c"] == first[j]["c"]]
    other = [p for p in cross if p not in same_stream]
    Ao = design([(first[i], first[j]) for i, j in other]) @ coef; yo = np.array([C[i, j] for i, j in other])
    lam = float(Ao @ yo / (Ao @ Ao))
    As = design([(first[i], first[j]) for i, j in same_stream]); ys = np.array([C[i, j] for i, j in same_stream])
    pred_same = lam * (As @ coef)
    groups = {}
    for (i, j), v in zip(within, y):
        a, b = first[i], first[j]
        k = ("same_teacher_" + a["t"]) if a["t"] == b["t"] else ("same_capability_" + a["c"]) if a["c"] == b["c"] else "neither"
        groups.setdefault("within_hub/" + k, []).append(float(v))
    for (i, j), v in zip(other, yo):
        a, b = first[i], first[j]
        k = ("same_teacher_" + a["t"]) if a["t"] == b["t"] else ("same_capability_" + a["c"]) if a["c"] == b["c"] else "neither"
        groups.setdefault("cross_hub/" + k, []).append(float(v))
    for (i, j), v in zip(same_stream, ys):
        groups.setdefault("cross_hub/same_stream_" + first[i]["t"] + "_" + first[i]["c"], []).append(float(v))
    return dict(coef=coef, resid_sd=float(resid.std(ddof=4)), lam=lam, cross_other_pred=Ao * lam, cross_other_meas=yo,
                same_pred=pred_same, same_meas=ys, groups=groups)


out = {"design": "G12, 8 first stages (hub -> second save): 2 hubs x {ergo, maverick} x {IF, reasoning}; labels inferred except 378bfb, d0f25b (maverick IF, public keys)",
       "model": "cos = a0 + aT_ergo*[both ergo] + aT_maverick*[both maverick] + aC*[same capability]; 12 within-hub pairs, 4 parameters",
       "bands": {}}
for band in BND:
    r = analyse(band)
    idx0 = np.where(X.band(band))[0]
    bs = np.array([np.r_[(q := analyse(band, rng.choice(idx0, len(idx0))))["coef"], q["lam"]] for _ in range(300)])
    ci = np.percentile(bs, [2.5, 97.5], axis=0)
    names = ["a0", "aT_ergo", "aT_maverick", "aC", "lambda_cross_hub"]
    vals = list(r["coef"]) + [r["lam"]]
    B = {"coef": {n: {"est": float(v), "ci95_tensor_bootstrap": [float(ci[0, i]), float(ci[1, i])]} for i, (n, v) in enumerate(zip(names, vals))},
         "within_hub_resid_sd": r["resid_sd"], "n_within_pairs": 12, "dof": 8,
         "group_means": {k: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)} for k, v in r["groups"].items()},
         "cross_hub_test_non_same_stream": {"n": 12, "pred": list(map(float, r["cross_other_pred"])), "meas": list(map(float, r["cross_other_meas"])),
                                            "rms_err": float(np.sqrt(np.mean((r["cross_other_pred"] - r["cross_other_meas"]) ** 2))),
                                            "corr": float(np.corrcoef(r["cross_other_pred"], r["cross_other_meas"])[0, 1])},
         "cross_hub_same_stream_test": {"n": 4, "additive_pred": list(map(float, r["same_pred"])), "meas": list(map(float, r["same_meas"])),
                                        "meas_over_pred": float(np.mean(r["same_meas"]) / np.mean(r["same_pred"]))}}
    out["bands"][band] = B
    print(f"\n== {band}: " + " ".join(f"{n}={v:+.3f}[{ci[0,i]:+.3f},{ci[1,i]:+.3f}]" for i, (n, v) in enumerate(zip(names, vals))) + f" resid sd {r['resid_sd']:.3f}")
    for k, v in sorted(r["groups"].items()): print(f"   {k:45s} n={len(v)} mean {np.mean(v):+.3f} range [{np.min(v):+.3f},{np.max(v):+.3f}]")
    print(f"   cross-hub other 12 pairs: rms err {B['cross_hub_test_non_same_stream']['rms_err']:.3f} corr {B['cross_hub_test_non_same_stream']['corr']:.2f}; same-stream additive pred {np.round(r['same_pred'],3)} meas {np.round(r['same_meas'],3)}")

# ---------- classifier: one labelled reference per class, leave one out ----------
allE = first + unl
cls = lambda d: d["t"] if d["t"] != "UNLISTED" else "unlisted"
clf = {}
for band in ["all", "upper", "lower", "q3"]:
    C = cosmat(allE, band); n = len(allE)
    res = {}
    for scheme in ["same_parent_2class", "same_hub_3class", "other_hub_3class", "any_3class"]:
        tot = {}; hit = {}; per_stage = []
        for i, d in enumerate(allE):
            if scheme == "same_parent_2class" and d["t"] == "UNLISTED":
                continue
            classes = ["ergo", "maverick"] if scheme == "same_parent_2class" else ["ergo", "maverick", "unlisted"]
            def ok(j):
                if j == i: return False
                q = allE[j]
                if scheme == "same_parent_2class": return q["e"][0] == d["e"][0]
                if scheme == "same_hub_3class": return q["hub"] == d["hub"] and q["e"][0] != d["e"][1] and q["e"][1] != d["e"][0]
                if scheme == "other_hub_3class": return q["hub"] != d["hub"]
                return q["e"][0] != d["e"][1] and q["e"][1] != d["e"][0]
            pools = [[j for j in range(n) if ok(j) and cls(allE[j]) == c] for c in classes]
            if any(len(p) == 0 for p in pools): continue
            h = t = 0
            for combo in itertools.product(*pools):
                pred = classes[int(np.argmax([C[i, j] for j in combo]))]
                h += pred == cls(d); t += 1
            per_stage.append((d["e"][1], cls(d), d["public"], h / t))
            tot[cls(d)] = tot.get(cls(d), 0) + 1; hit[cls(d)] = hit.get(cls(d), 0) + h / t
        res[scheme] = {"n_stages": {k: int(v) for k, v in tot.items()}, "accuracy_by_class": {k: hit[k] / tot[k] for k in tot},
                       "accuracy": sum(hit.values()) / sum(tot.values()), "n": int(sum(tot.values())),
                       "stages_always_right": int(sum(p[3] == 1 for p in per_stage)),
                       "public_key_stages": [dict(child=p[0], cls=p[1], frac_right=p[3]) for p in per_stage if p[2]],
                       "per_stage": [dict(child=p[0], cls=p[1], frac_right=p[3]) for p in per_stage]}
        print(f"{band:6s} {scheme:20s} acc {res[scheme]['accuracy']:.3f} n={res[scheme]['n']} by class {{" + ", ".join(f"{k}: {v:.2f} (n={tot[k]})" for k, v in res[scheme]["accuracy_by_class"].items()) + f"}} always-right {res[scheme]['stages_always_right']}")
    clf[band] = res
out["classifier"] = {"rule": "assign the held-out stage to the class of the reference with the highest cosine; one reference per class; every combination of references enumerated, accuracy = mean over held-out stages of the fraction of reference combinations that give the right class",
                     "schemes": {"same_parent_2class": "held-out first stage, references = its siblings from the same hub (ergo, maverick); chance 0.5",
                                 "same_hub_3class": "ergo/maverick/unlisted, references anywhere under the same hub, not adjacent to the held-out edge; chance 0.33",
                                 "other_hub_3class": "references only from the other hub's subtree (no shared parent); chance 0.33",
                                 "any_3class": "references anywhere in G12 not adjacent; chance 0.33"}, "bands": clf}
json.dump(out, open(OUT + "/teacher_factor.json", "w"), indent=1)
