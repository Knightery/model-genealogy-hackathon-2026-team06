"""Binade-boundary re-rounding model. One checkpoint's bf16 word histogram only.

A bf16 file cast once from a higher-precision run has, near a power of two B=2^k, counts proportional to the
rounding-cell width of each stored value: u/2 below B, 3u/4 at B itself, u above (u = spacing above B).  The
density h/width is then smooth across B.  If stored values are later moved by d (fine-tuning in float32 from the
stored file) and stored again, the value at B and its neighbours are redistributed with unequal thresholds
(u/4 downward, u/2 upward), which leaves a surplus just below B and a deficit at and above B.  kick(s) gives the
exact expected density ratio for a Gaussian d of sd s*u; a sequence of kicks composes."""
import numpy as np, json
from scipy.special import ndtr

NF, NC = 96, 48          # fine atoms below B, coarse atoms at/above B used for the exact kernel
W_F, W_C = 24, 12        # atoms reported/fitted on each side


def atoms():
    x = np.concatenate([-(np.arange(NF, 0, -1)) / 2.0, np.arange(NC).astype(float)])
    lo = np.concatenate([x[:NF] - .25, [-.25], x[NF + 1:] - .5])
    hi = np.concatenate([x[:NF] + .25, [.5], x[NF + 1:] + .5])
    return x, lo, hi


X_, LO_, HI_ = atoms()
WID = HI_ - LO_


def kernel(s):
    if s <= 0:
        return np.eye(len(X_))
    return ndtr((HI_[:, None] - X_[None, :]) / s) - ndtr((LO_[:, None] - X_[None, :]) / s)


def ratio(ss):
    """density ratio after successive Gaussian kicks of sd ss (units of u), on the fitted window."""
    m = WID.copy()
    for s in ss:
        m = kernel(s) @ m
    r = m / WID
    return r[NF - W_F:NF + W_C]


T_ = X_[NF - W_F:NF + W_C]
WW = WID[NF - W_F:NF + W_C]


def fold(h):
    h = h.astype(np.int64)
    return (h[..., :32768] + h[..., 32768:]).reshape(h.shape[:-1] + (256, 128))


def window(F, k):
    """counts on the fitted window around 2^k from a folded (256,128) histogram."""
    e = k + 127
    return np.concatenate([F[e - 1][128 - W_F:], F[e][:W_C]]).astype(float)


def glm(y, off, deg=3, it=30):
    """Poisson fit of y ~ exp(off + poly(t)); returns deviance and fitted mean."""
    A = np.vander(T_ / 12.0, deg + 1, increasing=True)
    b = np.zeros(deg + 1); b[0] = np.log(max(y.sum(), 1) / np.exp(off).sum())
    for _ in range(it):
        mu = np.exp(off + A @ b)
        g = A.T @ (y - mu); Hm = A.T @ (A * mu[:, None])
        try:
            d = np.linalg.solve(Hm + 1e-9 * np.eye(deg + 1), g)
        except np.linalg.LinAlgError:
            break
        b = b + d
        if np.abs(d).max() < 1e-10:
            break
    mu = np.exp(off + A @ b)
    with np.errstate(divide='ignore', invalid='ignore'):
        dev = 2 * np.sum(np.where(y > 0, y * np.log(y / mu), 0) - (y - mu))
    return dev, mu


def load(path):
    z = np.load(path)
    names = [str(n).replace('model.language_model.', 'model.') for n in z['names']]
    return names, json.loads(str(z['shapes'])), z['hist']


def comb(F, k, lo=0, hi=128):
    """Parity comb of binade [2^k, 2^(k+1)) from a folded histogram: (even - mean of the two odd neighbours) / even,
    summed over even mantissas 2..126 inside [lo, hi).  0 for a smooth file, 2/3 for a pure tie-to-even file
    (even:odd = 3:1), linear trends cancel.  Returns (comb, n_elements)."""
    r = F[k + 127].astype(float)
    ev, od = r[0::2], r[1::2]
    j = np.arange(1, 64); sel = (2 * j >= lo) & (2 * j < hi)
    num = (ev[1:] - 0.5 * (od[:-1] + od[1:]))[sel].sum(); den = ev[1:][sel].sum()
    return (num / den if den > 0 else float('nan')), float(r.sum())
