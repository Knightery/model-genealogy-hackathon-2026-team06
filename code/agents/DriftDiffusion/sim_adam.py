"""Planted-truth AdamW simulations with real bf16 rounding (no model, no text): checks of the closed forms.

Sim A  constant mean gradient (straight drift) + white noise, three schedules, three run lengths, two runs each.
   closed form (per coordinate, s2 = mean of mu^2/(mu^2+sigma^2), f = schedule, rho_k = (1-b1)/(1+b1) b1^|k|):
     E||D||^2/N   = lr0^2 [ s2 (sum f)^2 + (1-s2) sum_{s,t} f_s f_t rho_{s-t} ]
     E<D_a,D_b>/N = lr0^2 s2 (sum f_a)(sum f_b)                  (two runs, same mean gradient, independent noise)
Sim B  mean gradient that decorrelates with token lag (a "path"): mu_t = sum_k a_k z_k(t), z_k AR(1) processes shared by
   the two runs (same text at the same token index), independent noise per run.  With C_g(d) = sum_k a_k^2 phi_k^|d| / v,
     E<D_a(n1),D_b(n2)>/N = lr0^2 sum_{s<=n1} sum_{t<=n2} f_s f_t (C_g * w)(s-t),   w_d = (1-b1)/(1+b1) b1^|d|
   and the same double sum plus the noise term for the squared norm.
Both are stored through real bf16 (start on the grid = restart from a stored file), and the token estimator
T = MSD/k is run on the stored arrays.
"""
import json, sys, time
import numpy as np
OUT = "/home/ubuntu/studies/weight-genealogy-20261205/results/DriftDiffusion"
rng = np.random.default_rng(7)
B1, B2, EPS, WD = 0.9, 0.999, 1e-8, 0.01


def bf16(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def sched(n, shape, warm=0.05):
    t = (np.arange(n) + 0.5) / n
    f = {"constant": np.ones(n), "linear_to_zero": 1 - t, "cosine_to_zero": 0.5 * (1 + np.cos(np.pi * t))}[shape]
    w = max(1, int(warm * n)); f[:w] *= (np.arange(w) + 1) / w
    return f


def adamw(W0, grad_fn, f, lr0):
    W = W0.astype(np.float64).copy(); m = np.zeros_like(W); v = np.zeros_like(W)
    for t in range(len(f)):
        g = grad_fn(t)
        m = B1 * m + (1 - B1) * g; v = B2 * v + (1 - B2) * g * g
        mh = m / (1 - B1 ** (t + 1)); vh = v / (1 - B2 ** (t + 1))
        W -= lr0 * f[t] * (mh / (np.sqrt(vh) + EPS) + WD * W)
    return W


def wsum(f, kern):
    """sum_{s,t} f_s f_t kern(|s-t|) for one schedule; kern as array over lags"""
    n = len(f); c = np.correlate(f, f, "full")[n - 1:]   # c[d] = sum_t f_t f_{t+d}
    L = min(n, len(kern))
    return c[0] * kern[0] + 2 * (c[1:L] * kern[1:L]).sum()


def wsum2(fa, fb, kern):
    na, nb = len(fa), len(fb); tot = 0.0
    L = len(kern)
    for d in range(-min(L - 1, nb - 1), min(L - 1, na - 1) + 1):   # s - t = d
        s0 = max(0, d); s1 = min(na, nb + d)
        if s1 > s0:
            tot += kern[abs(d)] * (fa[s0:s1] * fb[s0 - d:s1 - d]).sum()
    return tot


res = {"A": [], "B": []}
N = 120_000
W0 = bf16(rng.normal(0, 0.03, N).astype(np.float32))
LR0 = 3e-6
lags = np.arange(4000); rho = (1 - B1) / (1 + B1) * B1 ** lags

# ---------------- Sim A ----------------
t0 = time.time()
for band, srms in [("no_drift", 0.0), ("drift", 0.03)]:
    s = np.abs(rng.normal(0, srms, N)) * rng.choice([-1, 1], N) if srms else np.zeros(N)
    mu = s / np.sqrt(1 - s ** 2); s2 = float((s ** 2).mean())
    for shape in ["constant", "linear_to_zero", "cosine_to_zero"]:
        runs = {}
        for n in [400, 800, 2000]:
            f = sched(n, shape)
            for rep in range(2):
                r = np.random.default_rng(1000 * n + rep + (17 if srms else 0) + hash(shape) % 97)
                W = adamw(W0, lambda t: mu + r.standard_normal(N), f, LR0)
                runs[(n, rep)] = (W - W0, bf16(W.astype(np.float32)).astype(np.float64) - W0, f)
        for n in [400, 800, 2000]:
            f = runs[(n, 0)][2]
            pred = LR0 ** 2 * (s2 * f.sum() ** 2 + (1 - s2) * wsum(f, rho))
            phys = np.mean([np.mean(runs[(n, r)][0] ** 2) for r in range(2)]); stor = np.mean([np.mean(runs[(n, r)][1] ** 2) for r in range(2)])
            res["A"].append(dict(band=band, shape=shape, n=n, quantity="msd", closed_form=pred, sim_physical=phys, sim_stored_bf16=stor,
                                 rel_step=float(np.sqrt(stor / np.mean(W0.astype(np.float64) ** 2))),
                                 flip=float(np.mean(runs[(n, 0)][1] != 0))))
        for (na, nb) in [(400, 400), (400, 800), (400, 2000), (800, 2000)]:
            fa, fb = runs[(na, 0)][2], runs[(nb, 1)][2]
            pred = LR0 ** 2 * s2 * fa.sum() * fb.sum()
            phys = float(np.mean(runs[(na, 0)][0] * runs[(nb, 1)][0])); stor = float(np.mean(runs[(na, 0)][1] * runs[(nb, 1)][1]))
            res["A"].append(dict(band=band, shape=shape, n=(na, nb), quantity="inner", closed_form=pred, sim_physical=phys, sim_stored_bf16=stor))
        # token estimator on stored arrays: k from the 400-step run
        k = np.mean(runs[(400, 0)][1] ** 2) / 400
        res["A"].append(dict(band=band, shape=shape, quantity="token_estimator", true=[800, 2000],
                             pred=[float(np.mean(runs[(n, 1)][1] ** 2) / k) for n in (800, 2000)]))
        print("A", band, shape, round(time.time() - t0), "s", flush=True)

# ---------------- Sim B ----------------
phis = np.array([0.5, 0.9, 0.97, 0.99, 0.997, 0.999, 0.9997])
taus = 1 / (1 - phis)
for Htarget in [0.5, 0.6, 0.75]:
    # amplitudes so that C(d) ~ d^(2H-2): weight a_k^2 ~ tau^(2H-2) per log-spaced mode
    a2 = taus ** (2 * Htarget - 2); a2 = a2 / a2.sum() * 0.02     # signal variance 2% of noise variance
    if Htarget == 0.5:
        a2 = np.zeros_like(a2); a2[0] = 0.02                        # short memory: one fast mode
    nmax = 2000
    v = 1 + a2.sum()
    Cg = (a2[None, :] * phis[None, :] ** lags[:, None]).sum(1) / v
    kern_sig = np.convolve(np.r_[Cg[:0:-1], Cg], np.r_[rho[:200][:0:-1], rho[:200]], "full")
    mid = len(kern_sig) // 2; kern_sig = kern_sig[mid:mid + 3500]
    kern_noise = rho / v
    seedz = 4242 + int(100 * Htarget)
    def make_runs():
        runs = {}
        for n in [400, 800, 2000]:
            f = sched(n, "constant")
            for rep in range(2):
                rz = np.random.default_rng(seedz)                     # shared text: same z path in every run
                z = rz.standard_normal((len(phis), N))
                rn = np.random.default_rng(99 + 7 * n + rep + int(1000 * Htarget))
                def g(t):
                    nonlocal z
                    if t > 0:
                        z = phis[:, None] * z + np.sqrt(1 - phis[:, None] ** 2) * rz.standard_normal((len(phis), N))
                    return (np.sqrt(a2)[:, None] * z).sum(0) + rn.standard_normal(N)
                W = adamw(W0, g, f, LR0)
                runs[(n, rep)] = (W - W0, bf16(W.astype(np.float32)).astype(np.float64) - W0, f)
        return runs
    runs = make_runs()
    obs_n = {}; obs_k = {}
    for n in [400, 800, 2000]:
        f = runs[(n, 0)][2]
        pred = LR0 ** 2 * (wsum(f, kern_sig) + wsum(f, kern_noise))
        phys = np.mean([np.mean(runs[(n, r)][0] ** 2) for r in range(2)]); stor = np.mean([np.mean(runs[(n, r)][1] ** 2) for r in range(2)])
        obs_n[n] = stor
        res["B"].append(dict(H_planted=Htarget, n=n, quantity="msd", closed_form=pred, sim_physical=phys, sim_stored_bf16=stor))
    for (na, nb) in [(400, 800), (400, 2000), (800, 2000)]:
        fa, fb = runs[(na, 0)][2], runs[(nb, 1)][2]
        pred = LR0 ** 2 * wsum2(fa, fb, kern_sig)
        phys = float(np.mean(runs[(na, 0)][0] * runs[(nb, 1)][0])); stor = float(np.mean(runs[(na, 0)][1] * runs[(nb, 1)][1]))
        obs_k[(na, nb)] = stor
        res["B"].append(dict(H_planted=Htarget, n=(na, nb), quantity="inner", closed_form=pred, sim_physical=phys, sim_stored_bf16=stor,
                             stored_cos=stor / np.sqrt(obs_n[na] * obs_n[nb]), proj_on_short=stor / obs_n[na]))
    # fit the three-parameter law M3 (c, rho, H) to the stored sim, exactly as on G31
    from scipy.optimize import least_squares
    T = np.array([1.0, 2.0, 5.0]); nn = np.array([obs_n[n] for n in (400, 800, 2000)]); kk = np.array([obs_k[p] for p in [(400, 800), (400, 2000), (800, 2000)]])
    PA = [(0, 1), (0, 2), (1, 2)]
    fb_ = lambda s, t, H: 0.5 * (s ** (2 * H) + t ** (2 * H) - abs(t - s) ** (2 * H))
    def r3(p):
        c, rh, H = p
        return np.r_[np.log(c * T ** (2 * H) / (nn / nn[0])), [(rh * c * fb_(T[i], T[j], H) - kk[q] / nn[0]) / np.sqrt(nn[i] * nn[j]) * nn[0] for q, (i, j) in enumerate(PA)]]
    fit = least_squares(r3, [1, 0.5, 0.5], bounds=([0, 0, 0.05], [10, 1, 1]))
    res["B"].append(dict(H_planted=Htarget, quantity="M3_fit_on_stored", c=fit.x[0], rho=fit.x[1], H=fit.x[2],
                         max_abs_log_err_norm=float(np.abs(fit.fun[:3]).max()), max_abs_cos_err=float(np.abs(fit.fun[3:]).max()),
                         true_shared_share_400=float(wsum(sched(400, "constant"), kern_sig) / (wsum(sched(400, "constant"), kern_sig) + wsum(sched(400, "constant"), kern_noise)))))
    print("B", Htarget, round(time.time() - t0), "s", res["B"][-1], flush=True)

json.dump(res, open(OUT + "/sim_adam.json", "w"), indent=1, default=float)
print("\nSim A: closed form vs simulation (physical | stored bf16)")
for r in res["A"]:
    if r["quantity"] == "token_estimator":
        print(f"  {r['band']:9s} {r['shape']:15s} token estimator true {r['true']} pred {np.round(r['pred'],0)}")
    else:
        cf = r["closed_form"]
        print(f"  {r['band']:9s} {r['shape']:15s} {r['quantity']:5s} n={str(r['n']):12s} closed {cf:.4e} phys {r['sim_physical']:.4e} ({(r['sim_physical']/cf-1)*100 if cf else float('nan'):+.1f}%) stored {r['sim_stored_bf16']:.4e} ({(r['sim_stored_bf16']/cf-1)*100 if cf else float('nan'):+.1f}%)" + (f" rel step {r['rel_step']:.2e} flip {r['flip']:.2f}" if 'flip' in r else ""))
print("Sim B")
for r in res["B"]:
    if r["quantity"] in ("msd", "inner"):
        cf = r["closed_form"]
        print(f"  H={r['H_planted']} {r['quantity']:5s} n={str(r['n']):12s} closed {cf:.4e} phys {r['sim_physical']:.4e} ({(r['sim_physical']/cf-1)*100:+.1f}%) stored {r['sim_stored_bf16']:.4e} ({(r['sim_stored_bf16']/cf-1)*100:+.1f}%)" + (f" cos {r['stored_cos']:.3f} proj {r['proj_on_short']:.2f}" if 'stored_cos' in r else ""))
