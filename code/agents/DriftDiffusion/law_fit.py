"""Item 1: fit drift+diffusion models to the three G31 runs (same mix, same base, 200/400/1000 Mtok total) per band,
then test the fitted law on data it never saw (A9 chain, G12 hubs).

Observables per band (6): n_i = <D_i,D_i>, k_ij = <D_i,D_j>, D_i = run_i - base (relative units, dd.py).
Models (T in units of 200 Mtok total = 50 M per stream):
  M0 pure diffusion           n = c T                      k = 0                                   (1 par)
  M1 straight drift+diffusion n = a T^2 + c T              k = a Ti Tj                             (2)
  M4 shared random-walk path  n = c T                      k = rho c min(Ti,Tj)                    (2)
  M3 shared path, memory H    n = c T^2H                   k = rho c/2 (Ti^2H+Tj^2H-|Ti-Tj|^2H)    (3)
  M2 path(kappa,H)+white      n = kappa T^2H + s2 T        k = kappa/2 (Ti^2H+Tj^2H-|Ti-Tj|^2H)    (3)
  R1 rank-one drift           n_i = a_i^2 + s2 T_i         k = a_i a_j                             (4)
Loss: norms as log ratios, inner products in cosine units (k_ij / sqrt(n_i n_j)).
"""
import sys, json
sys.path.insert(0, "/home/ubuntu/studies/weight-genealogy-20261205/agents/DriftDiffusion")
from dd import *
from scipy.optimize import least_squares

OUT = P + "/results/DriftDiffusion"
X = Fam("G31"); root = "f1321c"; runs = ["fc7a68", "13b7fe", "f1a05b"]; T = np.array([1.0, 2.0, 5.0])
PAIRS = [(0, 1), (0, 2), (1, 2)]
rng = np.random.default_rng(0)


def fbm(s, t, H):
    return 0.5 * (s ** (2 * H) + t ** (2 * H) - abs(t - s) ** (2 * H))


MODELS = {
    "M0_diffusion": (lambda p: (p[0] * T, [0 * 1.0 for _ in PAIRS]), [1.0], ["c"]),
    "M1_straight_drift": (lambda p: (p[0] * T ** 2 + p[1] * T, [p[0] * T[i] * T[j] for i, j in PAIRS]), [0.1, 0.9], ["a", "c"]),
    "M4_shared_walk": (lambda p: (p[0] * T, [p[1] * p[0] * min(T[i], T[j]) for i, j in PAIRS]), [1.0, 0.5], ["c", "rho"]),
    "M3_shared_path_H": (lambda p: (p[0] * T ** (2 * p[2]), [p[1] * p[0] * fbm(T[i], T[j], p[2]) for i, j in PAIRS]), [1.0, 0.5, 0.5], ["c", "rho", "H"]),
    "M2_path_plus_white": (lambda p: (p[0] * T ** (2 * p[2]) + p[1] * T, [p[0] * fbm(T[i], T[j], p[2]) for i, j in PAIRS]), [0.5, 0.5, 0.5], ["kappa", "s2", "H"]),
    "R1_rank_one": (lambda p: (p[:3] ** 2 + p[3] * T, [p[i] * p[j] for i, j in PAIRS]), [0.7, 1.0, 1.5, 0.5], ["a50", "a100", "a250", "s2"]),
}


def obs(mask, w=None):
    """n (3), k (3) on a tensor mask with optional tensor weights (bootstrap)."""
    idx = np.where(mask)[0]
    if w is not None:
        idx = w
    def ip(a, b):
        ia, ib, ir = X.idx[a], X.idx[b], X.idx[root]
        return float((X.G[idx, ia, ib] / X.base2[idx]).mean())
    n = np.array([ip(r, r) for r in runs]); k = np.array([ip(runs[i], runs[j]) for i, j in PAIRS])
    return n, k


def fit(name, n, k):
    f, p0, _ = MODELS[name]
    n0 = n[0]; nn = n / n0; kk = k / n0
    def res(p):
        pn, pk = f(np.asarray(p, float))
        pn = np.maximum(np.asarray(pn, float), 1e-12)
        r1 = np.log(pn / nn)
        r2 = [(pk[q] - kk[q]) / np.sqrt(nn[i] * nn[j]) for q, (i, j) in enumerate(PAIRS)]
        return np.concatenate([r1, r2])
    lo = [0] * len(p0); hi = [np.inf] * len(p0)
    if name in ("M3_shared_path_H", "M2_path_plus_white"):
        lo[2], hi[2] = 0.05, 1.0
    if name in ("M4_shared_walk", "M3_shared_path_H"):
        hi[1] = 1.0
    best = None
    for s in range(12):
        x0 = np.clip(np.array(p0) * np.exp(rng.normal(0, 0.5 if s else 0, len(p0))), np.array(lo) + 1e-6, np.minimum(hi, 50) - 1e-6)
        r = least_squares(res, x0, bounds=(lo, hi))
        if best is None or r.cost < best.cost:
            best = r
    pn, pk = f(best.x)
    return best.x, res(best.x), np.asarray(pn, float) * n0, np.asarray(pk, float) * n0


out = {"units": "T in units of 200 Mtok total (50 M per stream); c, kappa, s2 in units of the 50 M run's squared step n_50 (given per band as n50_rel2)",
       "obs_definition": "mean over 2-D layer tensors in band of <D_i,D_j>/||W_base||^2", "bands": {}}
for b in BANDS:
    mask = X.band(b); idx = np.where(mask)[0]
    n, k = obs(mask)
    cosm = [k[q] / np.sqrt(n[i] * n[j]) for q, (i, j) in enumerate(PAIRS)]
    B = {"n_tensors": int(mask.sum()), "n50_rel2": n[0], "norm_ratio_100_250": [n[1] / n[0], n[2] / n[0]],
         "cos_50_100,50_250,100_250": cosm, "k_over_n50": list(k / n[0]), "models": {}}
    print(f"\n== G31 band {b}: n ratios {n[1]/n[0]:.3f} {n[2]/n[0]:.3f}  k/n50 {np.round(k/n[0],3)}  cos {np.round(cosm,3)}")
    for name, (f, p0, pn_) in MODELS.items():
        x, r, pn, pk = fit(name, n, k)
        # bootstrap over tensors for parameter intervals
        bs = []
        for _ in range(200 if name in ("M3_shared_path_H", "M4_shared_walk", "M2_path_plus_white") else 0):
            w = rng.choice(idx, len(idx))
            nb, kb = obs(mask, w)
            bs.append(fit(name, nb, kb)[0] if name == "M4_shared_walk" else least_squares(
                lambda p: np.concatenate([np.log(np.maximum(np.asarray(f(p)[0], float), 1e-12) / (nb / nb[0])),
                                          [(f(p)[1][q] - kb[q] / nb[0]) / np.sqrt(nb[i] * nb[j] / nb[0] ** 2) for q, (i, j) in enumerate(PAIRS)]]),
                x, bounds=([0, 0, 0.05], [np.inf, 1.0 if name == "M3_shared_path_H" else np.inf, 1.0])).x)
        ci = {pn_[i]: [float(np.percentile([q[i] for q in bs], 2.5)), float(np.percentile([q[i] for q in bs], 97.5))] for i in range(len(x))} if bs else {}
        dof = 6 - len(x)
        B["models"][name] = {"params": dict(zip(pn_, map(float, x))), "ci95_tensor_bootstrap": ci, "dof": dof,
                             "max_abs_log_err_norm": float(np.abs(r[:3]).max()), "max_abs_cos_err": float(np.abs(r[3:]).max()),
                             "rms_resid": float(np.sqrt((r ** 2).mean())),
                             "pred_norm_ratio": [float(pn[1] / pn[0]), float(pn[2] / pn[0])],
                             "pred_cos": [float(pk[q] / np.sqrt(pn[i] * pn[j])) for q, (i, j) in enumerate(PAIRS)]}
        print(f"  {name:20s} " + " ".join(f"{a}={v:.3f}" for a, v in zip(pn_, x)) + f" | dof {dof} max|log n| {np.abs(r[:3]).max():.3f} max|dcos| {np.abs(r[3:]).max():.3f}"
              + (" ci " + " ".join(f"{a}[{v[0]:.3f},{v[1]:.3f}]" for a, v in ci.items()) if ci else ""))
    if "R1_rank_one" in B["models"]:
        p = B["models"]["R1_rank_one"]["params"]
        a2 = np.array([k[0] * k[1] / k[2], k[0] * k[2] / k[1], k[1] * k[2] / k[0]])
        B["rank_one_implied_diffusion_ratio"] = list(((n - a2) / (n - a2)[0]))
        print("  rank-one implied diffusion ratios", np.round((n - a2) / (n - a2)[0], 2), "(diffusion law says 1:2:5)")
    out["bands"][b] = B
json.dump(out, open(OUT + "/law_fit.json", "w"), indent=1)
