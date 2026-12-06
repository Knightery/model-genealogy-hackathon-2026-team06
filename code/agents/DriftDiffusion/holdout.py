"""Held-out test of the path law (M3): fit (c, rho, H) exactly on the 50 M and 250 M runs of G31 (3 numbers), predict the
100 M run's norm and its two overlaps (3 numbers per band), then read the 100 M run's token count from those three numbers."""
import sys, json
sys.path.insert(0, "/home/ubuntu/studies/weight-genealogy-20261205/agents/DriftDiffusion")
from dd import *
from scipy.optimize import brentq, least_squares
OUT = P + "/results/DriftDiffusion"
X = Fam("G31"); r = "f1321c"; a, b, c_ = "fc7a68", "13b7fe", "f1a05b"
fbm = lambda s, t, H: 0.5 * (s ** (2 * H) + t ** (2 * H) - abs(t - s) ** (2 * H))
rng = np.random.default_rng(5)
out = {}
def run(S):
    ip = lambda u, v: float((X.G[S, X.idx[u], X.idx[v]] / X.base2[S]).mean())
    n50, n100, n250 = ip(a, a), ip(b, b), ip(c_, c_); k12, k13, k23 = ip(a, b), ip(a, c_), ip(b, c_)
    H = np.log(n250 / n50) / (2 * np.log(5)); c = n50; rho = k13 / (c * fbm(1, 5, H))
    pred = dict(n100=c * 2 ** (2 * H), cos_50_100=rho * c * fbm(1, 2, H) / np.sqrt(n50 * c * 2 ** (2 * H)), cos_100_250=rho * c * fbm(2, 5, H) / np.sqrt(c * 2 ** (2 * H) * n250))
    meas = dict(n100=n100, cos_50_100=k12 / np.sqrt(n50 * n100), cos_100_250=k23 / np.sqrt(n100 * n250))
    T_norm = (n100 / c) ** (1 / (2 * H))
    res = lambda T: np.r_[np.log(c * T[0] ** (2 * H) / n100), (rho * c * fbm(1, T[0], H) - k12) / np.sqrt(n50 * n100), (rho * c * fbm(T[0], 5, H) - k23) / np.sqrt(n100 * n250)]
    T_all = least_squares(res, [2.0], bounds=([1.01], [4.99])).x[0]
    return dict(H=H, rho=rho, pred=pred, meas=meas, T_from_norm_Mtok_per_stream=50 * T_norm, T_from_norm_and_overlaps=50 * T_all)
for band in ["all", "lower", "upper", "q0", "q1", "q2", "q3"]:
    idx = np.where(X.band(band))[0]
    o = run(idx)
    bs = [run(rng.choice(idx, len(idx))) for _ in range(300)]
    o["T_from_norm_ci95"] = [float(np.percentile([q["T_from_norm_Mtok_per_stream"] for q in bs], p)) for p in (2.5, 97.5)]
    o["T_from_norm_and_overlaps_ci95"] = [float(np.percentile([q["T_from_norm_and_overlaps"] for q in bs], p)) for p in (2.5, 97.5)]
    out[band] = o
    print(f"{band:6s} H {o['H']:.3f} rho {o['rho']:.3f} | n100/n50 pred {o['pred']['n100']/ (o['meas']['n100']) :.3f}x meas | cos50,100 pred {o['pred']['cos_50_100']:.3f} meas {o['meas']['cos_50_100']:.3f} | cos100,250 pred {o['pred']['cos_100_250']:.3f} meas {o['meas']['cos_100_250']:.3f} | T(13b7fe) norm {o['T_from_norm_Mtok_per_stream']:.0f} {np.round(o['T_from_norm_ci95'],0)} all {o['T_from_norm_and_overlaps']:.0f} {np.round(o['T_from_norm_and_overlaps_ci95'],0)} (label 100, inferred)")
json.dump(out, open(OUT + "/g31_holdout.json", "w"), indent=1, default=float)
