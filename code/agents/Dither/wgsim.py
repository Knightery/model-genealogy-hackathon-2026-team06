"""Weight-space similarities, without loading a model. Requires torch.

Pass the *second* item returned by ``wg.load_raw`` after checking dtype == 'BF16'.
Raw arrays must contain native-endian uint16/int16 bf16 storage words (bf16 torch
is also accepted). Use device='cuda' on the node; CPU works without CUDA. All
subtractions are performed *after* exact widening, never in bf16 or bit-rank space.
For G12 branch discrimination use recommended_similarity() on a panel of
(base, parent_a, child_a, parent_b, child_b) tuples. The signed row_feature()
is its denoised representation. The spectral interface below is an alternative.
One matrix at a time: f = denoise(parent, child, device='cuda'); cache f and call
factor_cosine(f, g). ``similarity(p, c, q, d)`` does the same for a single pair.
These scores describe a selected signal subspace, not a corrected full-vector cosine.
"""
from __future__ import annotations

from typing import NamedTuple
import torch


class Factors(NamedTuple):
    """Compact approximation U diag(s) V.T, with column-orthonormal U and V."""
    U: torch.Tensor
    s: torch.Tensor
    V: torch.Tensor


def _bits(raw, device):
    a = torch.as_tensor(raw, device=device)
    if a.dtype not in (torch.uint16, torch.int16, torch.bfloat16):
        raise TypeError('expected uint16/int16 bf16 words or a torch.bfloat16 tensor')
    return a


def widen(raw, *, device=None):
    """Return an exactly widened float32 tensor. Never modifies the input memmap."""
    return _bits(raw, device).view(torch.bfloat16).float()


def increment(parent, child, *, device=None):
    """Physical child minus parent (same shape, finite bf16 inputs)."""
    p, c = widen(parent, device=device), widen(child, device=device)
    if c.shape != p.shape:
        raise ValueError('endpoints must have identical shapes')
    return c.sub_(p)


def parent_ulp(parent, *, device=None):
    """Positive outward spacing of |parent| (at 0 and subnormals, 2**-133).

    At exact powers of two the inward gap can be half this. A real difference
    divided by this spacing need not be an integer, especially across binades.
    """
    bits = _bits(parent, device).view(torch.int16).int()
    e = ((bits >> 7) & 255).clamp_min(1)
    return torch.ldexp(torch.ones_like(e, dtype=torch.float32), e - 134)


def _rsvd(a, rank, oversample, niter, seed):
    if a.ndim != 2 or min(a.shape) == 0 or rank <= 0 or oversample < 0 or niter < 0:
        raise ValueError('expected a nonempty matrix, rank > 0, oversample/niter >= 0')
    # Work on the tall orientation; the only full matrix lives in physical units.
    swap = a.shape[0] < a.shape[1]
    x = a.T if swap else a
    k = min(rank + oversample, x.shape[1]); r = min(rank, k)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    omega = torch.randn(x.shape[1], k, generator=rng, device=x.device, dtype=x.dtype)
    def qr(y): return torch.linalg.qr(y, mode='reduced').Q
    q = qr(x @ omega)
    for _ in range(niter):
        q = qr(x @ qr(x.T @ q))
    # SVD of the small-by-tall compression, not of the dense update.
    u, s, vh = torch.linalg.svd(q.T @ x, full_matrices=False)
    left, right = q @ u[:, :r], vh[:r].T.contiguous()
    return Factors(right, s[:r], left) if swap else Factors(left, s[:r], right)


@torch.no_grad()
def denoise(parent, child, *, device=None, rank=16, oversample=12, niter=3, seed=731):
    """Return the signed rank-``rank`` randomized SVD of a physical delta.

    Storage is O(rank * (rows+cols)) for the returned factors. Rank is a
    feature scale, not evidence of an exact low-rank update; compare a
    sign-randomized null spectrum. Different matrices must not be concatenated
    along a fictitious row/column axis. Torch RNG global state is untouched.
    """
    return _rsvd(increment(parent, child, device=device), rank, oversample, niter, seed)


def factor_moments(f: Factors, g: Factors):
    """Return physical (dot, energy_f, energy_g) of two low-rank reconstructions.

    For a panel of matrices, sum these triples with the same positive weight
    per matrix for all pairs, *then* normalize. No dense reconstruction needed.
    """
    u, s, v = f; a, t, b = g
    if u.shape[0] != a.shape[0] or v.shape[0] != b.shape[0]:
        raise ValueError('factors belong to different matrix shapes')
    dot = ((u.T @ a) * (v.T @ b) * s[:, None] * t[None, :]).sum(dtype=torch.float64)
    return dot, s.double().square().sum(), t.double().square().sum()


def factor_cosine(f: Factors, g: Factors):
    """Signed Frobenius cosine of two factorized deltas (NaN if either is zero)."""
    dot, x, y = factor_moments(f, g)
    return dot / (x*y).sqrt()


def similarity(parent_a, child_a, parent_b, child_b, **kwargs):
    """Signed low-rank matrix cosine; kwargs as in denoise(). Not a probability."""
    return factor_cosine(denoise(parent_a, child_a, **kwargs),
                         denoise(parent_b, child_b, **kwargs))


def phase_variance(u, h):
    """Variance of Q_h(x+u)-Q_h(x) for uniform x mod h; constant-spacing cells."""
    frac = torch.remainder(u / h, 1.)
    return h.square() * frac * (1.-frac)


def phase_cross_bias(u, v, h, *, shared):
    """Per-element expected excess dot under *common uniform phase*, given pilot u,v.

    'consecutive': (x->x+u, x+u->x+u+v). 'parent': (x->x+u, x->x+v).
    'disjoint': independent phases. Exchange signs/orientations before use for
    other incidences. This is not the iid endpoint h²/12 approximation. Exact
    on an infinite uniform lattice given the latent updates, not for rounded
    restart training, independent stochastic quantizers or binade crossings.
    A pilot distribution/independent high-resolution proxy is needed in practice.
    """
    vu, vv = phase_variance(u,h), phase_variance(v,h)
    if shared == 'disjoint': return torch.zeros_like(vu+vv)
    if shared == 'consecutive': return (phase_variance(u+v,h)-vu-vv)/2
    if shared == 'parent': return (vu+vv-phase_variance(u-v,h))/2
    raise ValueError('shared must be consecutive, parent or disjoint')


def debiased_inner(parent_a, child_a, parent_b, child_b, *, cross_bias=0., device=None):
    """Physical dot less the *total* calibrated excess inner product (scalar).

    In the uniform-phase model use 0 for unrelated independent phases, or sum
    phase_cross_bias on independent pilot updates and average pilot realizations.
    For independent high-resolution endpoint errors use sum_j s_aj s_bj V_j
    over shared endpoints (s=+1 child, -1 parent; V_j total error variance).
    Neither correction is universally identifiable from stored bits. A thresholded
    restart needs a separate response calibration even when endpoints are disjoint.
    """
    a = increment(parent_a, child_a, device=device); b = increment(parent_b, child_b, device=device)
    if a.shape != b.shape: raise ValueError('increments must have identical shapes')
    return (a*b).sum(dtype=torch.float64) - cross_bias


@torch.no_grad()
def replay_bias(parent_a, parent_b, pilot_u, pilot_v, *, relation='disjoint',
                start='rounded', second='continue', seed=731, device=None):
    """Estimate per-coordinate (dot, energy_a, energy_b) bias by re-quantization.

    Supply representative *raw* parent samples and physical float pilot update
    draws of the same shape. Use paired pilots for correlated edges. On G12 we
    sampled paired increments on fine-|W| calibration coordinates and replayed
    them on a disjoint sample from the same tensor. This assumes transport of
    the update law across magnitudes. Multiply returned means by tensor size
    before subtracting from total moments; first component goes to debiased_inner.
    For consecutive edges the second initial state is constructed from the
    first; pass None for parent_b. For siblings pass relation='parent'.
    'rounded' fixes initial phase to zero; 'uniform' samples the actual parent
    rounding cell. 'continue' keeps the pre-save master on consecutive edges,
    whereas 'reset' uses its bf16 save. No clipping of corrected moments.
    """
    a = widen(parent_a, device=device)
    u, v = [torch.as_tensor(t, device=a.device, dtype=torch.float32) for t in (pilot_u, pilot_v)]
    if not (a.shape == u.shape == v.shape) or not a.numel():
        raise ValueError('parent and both pilot samples must have the same nonempty shape')
    if start not in ('rounded', 'uniform') or second not in ('continue', 'reset'):
        raise ValueError('unknown initialization or continuation mode')
    g = torch.Generator(device=a.device).manual_seed(seed)
    def q(t): return t.bfloat16().float()
    def origin(p):
        if start == 'rounded': return p
        b = p.bfloat16()
        lo = (torch.nextafter(b, torch.full_like(b, -float('inf'))).float() - p) / 2
        hi = (torch.nextafter(b, torch.full_like(b, float('inf'))).float() - p) / 2
        z = p + (lo + (hi-lo)*torch.rand(p.shape, device=p.device, generator=g))
        return torch.where(q(z) == p, z, p)
    z = origin(a); save = q(z + u); x = save - a
    if relation == 'consecutive': y = q((z + u if second == 'continue' else save) + v) - save
    elif relation == 'parent': y = q(z + v) - a
    elif relation == 'disjoint':
        b = widen(parent_b, device=a.device)
        if b.shape != a.shape: raise ValueError('second parent has different shape')
        y = q(origin(b) + v) - b
    else: raise ValueError('relation must be disjoint, parent or consecutive')
    return tuple(t.mean(dtype=torch.float64) for t in (x*y-u*v, x*x-u*u, y*y-v*v))


def row_feature(parent, child, *, device=None):
    """Signed row sums of a physical matrix delta, divided by sqrt(column count).

    These features compare coherent row motion, not update energy per row.
    For a matrix panel sum feature dots and energies / base Frobenius norm²,
    then normalize once. Use exactly the same matrices/weights for the null.
    """
    x = increment(parent, child, device=device)
    if x.ndim != 2 or not x.shape[1]: raise ValueError('expected matrix with columns')
    return x.sum(dim=1) / x.shape[1]**.5


def row_similarity(parent_a, child_a, parent_b, child_b, *, device=None):
    """Single-matrix cosine of signed row features; NaN on a zero feature."""
    a = row_feature(parent_a, child_a, device=device).double()
    b = row_feature(parent_b, child_b, device=device).double()
    return (a @ b) / (torch.linalg.vector_norm(a)*torch.linalg.vector_norm(b))


def recommended_similarity(matrices, *, device=None):
    """Recommended G12 hard-control discriminator: signed row-pooled panel cosine.

    ``matrices`` yields (public_base, parent_a, child_a, parent_b, child_b), all
    raw bf16 bit-pattern matrices of the same shape within each tuple. Streams
    one tuple at a time. Implicit feature per matrix is row_feature / ||base||_F.
    Calibrated on q/k layers 4,16,28,40 and down_proj layer 22, not a teacher or
    dose probability. Zero signal returns NaN. For a high-contrast low-rank view
    instead, use denoise(...,rank=4) and aggregate factor_moments / ||base||².
    """
    total = None
    for base, p, c, q, d in matrices:
        raw = [_bits(x, device) for x in (base, p, c, q, d)]
        if any(x.shape != raw[0].shape for x in raw[1:]):
            raise ValueError('base and both edges must have identical matrix shapes')
        norm2 = torch.linalg.vector_norm(widen(raw[0]), dtype=torch.float64).square()
        if not norm2 > 0: raise ValueError('invalid base norm for relative weighting')
        a = row_feature(raw[1], raw[2]).double(); b = row_feature(raw[3], raw[4]).double()
        moments = torch.stack([a@b, a@a, b@b]) / norm2
        total = moments if total is None else total + moments
    if total is None: raise ValueError('expected at least one panel matrix')
    return total[0] / (total[1] * total[2]).sqrt()
