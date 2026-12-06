"""Momentum clock: count optimizer steps from a run that was saved twice. Weights only.

Adam's momentum remembers about 1/(1-b1) = 10 steps. So the displacement after a mid-run save is positively
correlated with the displacement before it, by an amount fixed by the learning rate at the save, while the
displacement after the save grows with the number of steps after it. Three physical numbers per run
(Q1 = mean-square displacement before the save, Q12 after it, cross = their mean product; from the microscope)
give three unknowns for a given schedule family: total steps T, save step t1, peak learning rate lr0.
The simulator is plain Adam (b1 .9, b2 .999, eps 1e-8) on white-noise gradients.
"""
import json, os, sys
import numpy as np

P = os.path.expanduser("~/studies/weight-genealogy-20261205")


def sched(kind, T, warm=0.0):
    k = np.arange(T, dtype=float)
    W = int(round(warm * T))
    if kind == "const":
        f = np.ones(T)
    elif kind == "linear":
        f = (T - k) / max(T - W, 1)
    elif kind == "cosine":
        f = 0.5 * (1 + np.cos(np.pi * (k - W) / max(T - W, 1)))
    else:
        raise ValueError(kind)
    if W > 0:
        f[:W] = k[:W] / W
    return f


def simulate(f, N=120000, seed=0, b1=0.9, b2=0.999, eps=1e-8):
    rng = np.random.default_rng(seed)
    m = np.zeros(N); v = np.zeros(N); x = np.zeros(N)
    traj = np.empty((len(f) + 1, N), np.float32); traj[0] = 0
    for k, lr in enumerate(f):
        g = rng.standard_normal(N)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        x = x - lr * (m / (1 - b1 ** (k + 1))) / (np.sqrt(v / (1 - b2 ** (k + 1))) + eps)
        traj[k + 1] = x
    return traj


def curves(kind, T, warm):
    tr = simulate(sched(kind, T, warm)).astype(np.float64)
    end = tr[-1]
    q2 = (end ** 2).mean()
    q1 = (tr ** 2).mean(1)
    d = end[None, :] - tr
    q12 = (d ** 2).mean(1)
    cr = (tr * d).mean(1)
    return q1, q12, cr, q2


if __name__ == "__main__":
    obs = json.load(open(P + "/results/Main/momentum_obs.json"))
    fams = [("const", 0.0), ("linear", 0.0), ("linear", 0.05), ("linear", 0.10), ("cosine", 0.0), ("cosine", 0.05), ("cosine", 0.10)]
    Ts = sorted(set(int(round(x)) for x in np.geomspace(8, 700, 56)))
    table = {}
    for kind, warm in fams:
        table[(kind, warm)] = {T: curves(kind, T, warm) for T in Ts}
    out = {}
    for band in ("q0", "low"):
        print(f"\n##### band {band}")
        for kind, warm in fams:
            rows = []
            for o in obs:
                q1, q12, q2, cr = o[band]["q1"], o[band]["q12"], o[band]["q2"], o[band]["cross"]
                s_obs, c_obs = q1 / q2, cr / np.sqrt(q1 * q12)
                best = None
                for T in Ts:
                    Q1, Q12, CR, Q2 = table[(kind, warm)][T]
                    with np.errstate(all="ignore"):
                        s = Q1 / Q2
                        c = CR / np.sqrt(Q1 * Q12)
                    err = ((s - s_obs) / 0.005) ** 2 + ((c - c_obs) / 0.01) ** 2
                    err[~np.isfinite(err)] = np.inf
                    t1 = int(np.argmin(err[1:-1])) + 1
                    if best is None or err[t1] < best[0]:
                        best = (float(err[t1]), T, t1, float(np.sqrt(q2 / Q2)))
                rows.append(dict(chain=o["chain"], stream=o["stream"], T=best[1], t1=best[2], lr0=best[3], misfit=best[0], s_obs=s_obs, c_obs=c_obs))
            lr = np.array([r["lr0"] for r in rows]); T = np.array([r["T"] for r in rows]); fr = np.array([r["t1"] / r["T"] for r in rows])
            print(f"{kind:7s} warmup {warm:.2f}: lr0 median {np.median(lr):.3e} (spread {lr.std() / lr.mean() * 100:4.1f} %) | T {T.min()}-{T.max()} | save at {fr.min():.3f}-{fr.max():.3f} of the run | steps after save {min(r['T'] - r['t1'] for r in rows)}-{max(r['T'] - r['t1'] for r in rows)} | worst misfit {max(r['misfit'] for r in rows):.1f}")
            out[f"{band}/{kind}/{warm}"] = rows
    json.dump(out, open(P + "/results/Main/momentum_clock_fit.json", "w"), indent=1)
