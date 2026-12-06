"""White-noise Adam model of a fine-tuning run (b1 .9, b2 .999, eps 1e-8, no weight decay), unit peak learning rate.
Everything is in units of lr0 (displacement) or lr0^2 (mean-square displacement).
  final(recipe, T)            -> end displacement of N coordinates (common random numbers across T: sibling runs
                                 that read the same batches in the same order share their noise)
  saves(recipe, T)            -> per save step t1: Q1, Q12, cross (mid-run save of one run)
  quanta(recipe, T)           -> displacement of a coordinate whose gradient is non-zero at one step only, per step
recipe = (kind, warmup_steps) with kind in const / linear / cosine and the Hugging Face step convention."""
import functools
import numpy as np

N = 60000
TMAX = 2600
_rng = np.random.default_rng(12345)
_G = None


def noise():
    global _G
    if _G is None:
        _G = _rng.standard_normal((TMAX, N)).astype(np.float32)
    return _G


def sched(kind, T, W=0):
    k = np.arange(T, dtype=float)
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


def _run(f, keep=False, b1=0.9, b2=0.999, eps=1e-8):
    G = noise()
    m = np.zeros(N); v = np.zeros(N); x = np.zeros(N)
    tr = np.empty((len(f) + 1, N), np.float32) if keep else None
    if keep:
        tr[0] = 0
    for k, lr in enumerate(f):
        g = G[k].astype(np.float64)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        x = x - lr * (m / (1 - b1 ** (k + 1))) / (np.sqrt(v / (1 - b2 ** (k + 1))) + eps)
        if keep:
            tr[k + 1] = x
    return tr if keep else x.astype(np.float32)


@functools.lru_cache(maxsize=4096)
def final(recipe, T):
    return _run(sched(recipe[0], T, recipe[1]))


@functools.lru_cache(maxsize=512)
def saves(recipe, T):
    tr = _run(sched(recipe[0], T, recipe[1]), keep=True).astype(np.float64)
    end = tr[-1]
    d = end[None, :] - tr
    return (tr ** 2).mean(1), (d ** 2).mean(1), (tr * d).mean(1), float((end ** 2).mean())


def Q(recipe, T):
    return float((final(recipe, T).astype(np.float64) ** 2).mean())


def C(recipe, Ta, Tb):
    return float((final(recipe, Ta).astype(np.float64) * final(recipe, Tb)).mean())


@functools.lru_cache(maxsize=512)
def quanta(recipe, T, b1=0.9, b2=0.999):
    f = sched(recipe[0], T, recipe[1])
    t = np.arange(1, T + 1)
    out = np.zeros(T)
    for s in range(1, T + 1):
        k = np.arange(0, T - s + 1)
        tt = s + k
        out[s - 1] = (f[tt - 1] * (1 - b1) * b1 ** k / (1 - b1 ** tt) * np.sqrt((1 - b2 ** tt) / ((1 - b2) * b2 ** k))).sum()
    return out


def invert_Q(recipe, q_over_lr2, lo=4, hi=TMAX - 1):
    """Number of steps whose simulated mean-square displacement equals q_over_lr2 (linear interpolation)."""
    Ts = np.unique(np.round(np.geomspace(lo, hi, 90)).astype(int))
    qs = np.array([Q(recipe, int(T)) for T in Ts])
    return float(np.interp(q_over_lr2, qs, Ts))
