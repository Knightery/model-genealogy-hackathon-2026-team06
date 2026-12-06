"""Conditional BF16 endpoint scores for independent Gaussian kicks followed by RNE.

The initial continuous density is approximated as locally constant in *physical*
weight units. Casting it once gives mass proportional to the distance between
adjacent rounding midpoints, not equal mass per word. Round again after EVERY
kick. There is no separate density-slope or within-cell residual parameter.
"""

import numpy as np
try:
    from scipy.special import ndtr
except ModuleNotFoundError:
    # The GPU inference venv has Torch but no SciPy. erfc keeps the small negative tail.
    import torch

    def ndtr(x):
        return (0.5 * torch.special.erfc(torch.as_tensor(x) * (-2.0 ** -0.5))).numpy()


# A window is fixed before observing an endpoint: the power of two and its
# eight immediate neighbours on either side in magnitude-word order. Windows
# never overlap (successive positive powers of two are 128 words apart).
_RADIUS = 8
_HALO_CAP = 512  # words on each side; beyond this the grid gets dense toward zero
_TAIL_SD = 16.0  # phi(16) < 1.1e-56; applies separately at every step
_SIGN = 0x8000


def _grid(k, radius):
    """Centres and exact RNE edges of 2**k +/- radius magnitude words."""
    # Decode normal BF16 numbers, including one extra neighbour at EACH end
    # so even the outermost prior and transition cells have their true width.
    exp_delta, mantissa = np.divmod(np.arange(-radius - 1, radius + 2), 128)
    x = np.ldexp(1.0 + mantissa / 128.0, k + exp_delta)
    return x[1:-1], (x[:-1] + x[1:]) * 0.5


def _transition(x, edges, sigma):
    """T[dest,source] and dT/dalpha, for mean shift +alpha*sigma."""
    # z can legitimately overflow to infinity for a subnormal input sigma.
    with np.errstate(over="ignore", under="ignore"):
        z = (edges[:, None] - x) / sigma
        lo, hi = z[:-1], z[1:]
        # Reflect the right tail to avoid subtracting CDFs both rounded to 1.
        right = lo > 0
        prob = ndtr(np.where(right, -lo, hi)) - ndtr(np.where(right, -hi, lo))
        phi = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    return prob, phi[:-1] - phi[1:]


def _window_score(x, edges, window, sigmas):
    """Compute only ancestors of the window; None if its halo does not fit."""
    ancestry = [window]
    for sigma in reversed(sigmas):
        dest = ancestry[-1]
        # Work backwards from the actual outer edges, not endpoint centres.
        # Every omitted path has a >16-sigma jump into a retained cell at
        # some stage. Never reflect or renormalize mass at an artificial edge.
        reach = _TAIL_SD * sigma
        low, high = edges[dest.start] - reach, edges[dest.stop] + reach
        if low < x[0] or high > x[-1]:
            return None
        ancestry.append(slice(x.searchsorted(low), x.searchsorted(high, side="right")))
    ancestry.reverse()

    prior = ancestry[0]
    # First column is probability mass (arbitrary common scale); subsequent
    # columns are derivatives in chronological order. Earlier derivatives are
    # transported by T, whereas this stage injects (dT/dalpha) @ incoming p.
    state = np.diff(edges[prior.start:prior.stop + 1])[:, None]
    for j, sigma in enumerate(sigmas):
        source, dest = ancestry[j:j + 2]
        prob, deriv = _transition(x[source], edges[dest.start:dest.stop + 1], sigma)
        state = np.column_stack((prob @ state, deriv @ state[:, 0]))

    mass, deriv = state[:, 0], state[:, 1:]
    # d log[p(word)/sum_window p] = d log p - E_window[d log p].
    return (deriv / mass[:, None] - deriv.sum(axis=0) / mass.sum()).T


def tables(sigmas):
    """Return (score, coarse, group), indexed by the unsigned 16-bit BF16 word.

    sigmas: 1--3 finite positive physical standard deviations, earliest first.
    score[j,w] (float32) differentiates the log conditional mass at zero with
    respect to the *dimensionless* alpha shifting stage j's mean by +alpha*sd.
    Positive always means increasing the numerical weight, not its magnitude.

    Each retained signed window at +/-2**k (k=-11..-2) is masked in full to
    its signed centre bit pattern, used as both coarse word and group ID, even
    for members of negligible score. Outside: coarse=w, group=0, score=0
    (also for both zeros and every infinity/NaN payload). Both maps are uint16.
    A binade is skipped symmetrically if its backwards 16-sd-per-stage halo
    needs more than 512 words on either side. In particular, halos reaching
    zero would span thousands of finer words; clipping them would introduce a
    spurious directed signal. Only the positive grid needs explicit integration
    since p(-w;alpha)=p(w;-alpha) under this prior.
    """
    if not isinstance(sigmas, (tuple, list)) or not 1 <= len(sigmas) <= 3:
        raise ValueError("expected a list or tuple of 1 to 3 standard deviations")
    sds = np.asarray(sigmas, dtype=np.float64)
    if sds.ndim != 1 or not np.all(np.isfinite(sds) & (sds > 0)):
        raise ValueError("standard deviations must be finite positive scalars")
    sigmas = tuple(map(float, sds))  # Python float handles a huge halo as +inf

    score = np.zeros((len(sigmas), 65536), dtype=np.float32)
    coarse = np.arange(65536, dtype=np.uint16)
    group = np.zeros(65536, dtype=np.uint16)
    window = slice(_HALO_CAP - _RADIUS, _HALO_CAP + _RADIUS + 1)
    for k in range(-11, -1):
        x, edges = _grid(k, _HALO_CAP)
        value = _window_score(x, edges, window, sigmas)
        if value is None:
            continue
        for sign in (0, _SIGN):
            b = sign | ((k + 127) << 7)
            words = slice(b - _RADIUS, b + _RADIUS + 1)
            score[:, words] = -value if sign else value
            coarse[words] = group[words] = b
    return score, coarse, group


def self_check():
    """Check every stage/sign by physical-shift finite differences, plus a flat-grid null."""
    k = -5
    h = 2.0 ** (k - 7)  # spacing on the wider side
    sigmas = (0.35 * h, 0.65 * h, 0.45 * h)
    actual, coarse, group = tables(sigmas)
    x, edges = _grid(k, 80)  # independent wide, fixed-domain reference
    window = slice(80 - _RADIUS, 81 + _RADIUS)
    eps = 1e-4
    worst = 0.0
    for sign in (0, _SIGN):
        b = sign | ((k + 127) << 7)
        # In physical order the negative words run BACKWARDS in memory.
        words = np.arange(b - _RADIUS, b + _RADIUS + 1)
        src, bounds = x, edges
        if sign:
            words, src, bounds = words[::-1], -x[::-1], -edges[::-1]
        np.testing.assert_array_equal(coarse[words], np.full_like(words, b))
        np.testing.assert_array_equal(group[words], np.full_like(words, b))

        def log_mass(stage, alpha):
            p = np.diff(bounds)
            for i, sd in enumerate(sigmas):
                shifted = src + (alpha * sd if i == stage else 0.0)
                cdf = ndtr((bounds[:, None] - shifted) / sd)
                p = np.diff(cdf, axis=0) @ p
            p = p[window]
            return np.log(p / p.sum())

        for j in range(len(sigmas)):
            fd = (log_mass(j, eps) - log_mass(j, -eps)) / (2 * eps)
            assert np.max(np.abs(fd)) > 1e-4, "finite difference has no signal"
            np.testing.assert_allclose(actual[j, words], fd, rtol=2e-5, atol=2e-8)
            worst = max(worst, float(np.max(np.abs(actual[j, words] - fd))))

    skipped = group == 0
    np.testing.assert_array_equal(coarse[skipped], np.flatnonzero(skipped))
    assert not actual[:, skipped].any()
    flat = _window_score(np.arange(161) * h, (np.arange(162) - 0.5) * h, window, sigmas)
    np.testing.assert_allclose(flat, 0.0, atol=2e-14)
    return {"max_abs_fd_error": worst, "max_abs_flat_score": float(np.abs(flat).max())}


if __name__ == "__main__":
    print(self_check())
