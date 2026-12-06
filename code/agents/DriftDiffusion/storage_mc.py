"""A9 chain: is each save a restart from the stored file or one run continued?  Replay with real bf16 rounding.

Uses the storage model of Dither/TheoryReferee (not re-derived): restart d = Q(S_prev + u) - S_prev, continue d = Q(x + u) - Q(x).
Planted: Gaussian weights on the bf16 grid; physical increments u_i = sigma_i * s * z_i with a per-coordinate log-normal scale s
(log-sd tau) and Gaussian z with correlation matrix R.  For each storage mode the 7 physical parameters are fitted to the 6
stored Gram numbers (3 increment norms, 3 cross terms) plus the first flip rate; the 4 other flip rates are the held-out test.
"""
import sys, json
sys.path.insert(0, "/home/ubuntu/studies/weight-genealogy-20261205/agents/DriftDiffusion")
from dd import *
from scipy.optimize import least_squares
OUT = P + "/results/DriftDiffusion"
X = Fam("A9"); r = "de732c"; ch = ["9bce30", "7bfc48", "627607"]; seg = [(r, ch[0]), (ch[0], ch[1]), (ch[1], ch[2])]
rng = np.random.default_rng(3); N = 600_000


def bf16(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32).astype(np.float64)


w0 = bf16(rng.standard_normal(N).astype(np.float32)); Z = rng.standard_normal((3, N)); S0 = rng.standard_normal(N)
w2 = float(np.mean(w0 ** 2))


def stored(p, mode):
    s1, s2, s3, c12, c13, c23, tau = p
    R = np.array([[1, c12, c13], [c12, 1, c23], [c13, c23, 1]])
    ev, V = np.linalg.eigh(R); Lm = V * np.sqrt(np.clip(ev, 1e-9, None))
    sc = np.exp(tau * S0 - tau ** 2)          # E s^2 = 1
    u = (Lm @ Z) * sc * np.array([s1, s2, s3])[:, None]
    S1 = bf16(w0 + u[0])
    if mode == "restart":
        S2 = bf16(S1 + u[1]); S3 = bf16(S2 + u[2])
    else:
        S2 = bf16(w0 + u[0] + u[1]); S3 = bf16(w0 + u[0] + u[1] + u[2])
    d = [S1 - w0, S2 - S1, S3 - S2]
    n = [np.mean(x ** 2) / w2 for x in d]
    x = [np.mean(d[0] * d[1]) / w2, np.mean(d[0] * d[2]) / w2, np.mean(d[1] * d[2]) / w2]
    fl = [np.mean(d[0] != 0), np.mean(d[1] != 0), np.mean(d[2] != 0), np.mean(S2 != w0), np.mean(S3 != w0)]
    phys = [np.mean(u[i] ** 2) / w2 for i in range(3)]
    return np.array(n), np.array(x), np.array(fl), np.array(phys)


res = {}
for band in ["all", "lower", "upper"]:
    Nn = np.array([X.r2(s, band) for s in seg]); Xc = np.array([X.ip(seg[0], seg[1], band), X.ip(seg[0], seg[2], band), X.ip(seg[1], seg[2], band)])
    fl = np.array([X.flip(e, band) for e in seg + [(r, ch[1]), (r, ch[2])]])
    res[band] = {"measured": dict(norm2=list(Nn), cross=list(Xc), flips=list(fl))}
    for mode in ["restart", "continue"]:
        def resid(p):
            n, x, f, _ = stored(p, mode)
            return np.r_[np.log(n / Nn), (x - Xc) / np.sqrt(Nn[[0, 0, 1]] * Nn[[1, 2, 2]]) * 5, (f[0] - fl[0]) * 5]
        p0 = np.r_[np.sqrt(Nn), 0.15, 0.2, 0.2, 0.5]
        fit = least_squares(resid, p0, bounds=([1e-5] * 3 + [-0.5] * 3 + [0.0], [1] * 3 + [0.9] * 3 + [2.0]), diff_step=1e-2)
        n, x, f, ph = stored(fit.x, mode)
        res[band][mode] = dict(params=dict(zip(["s1", "s2", "s3", "c12", "c13", "c23", "tau"], map(float, fit.x))), fit_resid_max=float(np.abs(fit.fun).max()),
                               flips_pred=list(f), heldout_flip_abs_err=list(np.abs(f[1:] - fl[1:])), heldout_flip_mae=float(np.abs(f[1:] - fl[1:]).mean()),
                               physical_increment_ratio=list(ph / ph[0]), stored_over_physical=list(n / ph))
        print(band, mode, "fit resid", round(float(np.abs(fit.fun).max()), 4), "flips pred", np.round(f, 3), "meas", np.round(fl, 3), "held-out MAE", round(float(np.abs(f[1:] - fl[1:]).mean()), 4),
              "| physical inc ratio", np.round(ph / ph[0], 3), "stored/physical", np.round(n / ph, 3), "phys cos", np.round(fit.x[3:6], 3), "tau", round(float(fit.x[6]), 2), flush=True)
json.dump(res, open(OUT + "/a9_storage_replay.json", "w"), indent=1, default=float)
