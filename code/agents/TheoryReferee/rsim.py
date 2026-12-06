"""Pillar-1 referee simulation: bf16 storage of float32 trajectories, planted truth.

Storage models
  A   one float32 trajectory, bf16 snapshots (children branch from the UNROUNDED parent)
  B   every stage restarts from the STORED bf16 parent:  child = bf16(stored_parent + u)
  Bp  hub is stored (on grid); the chain then continues in float32 with bf16 snapshots
Synthetic only: random matrices, no model, no text.
"""
import numpy as np

def bf16(x):
    """float32 -> nearest bfloat16 (ties to even), returned as float32."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((b >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    return ((b + r) & np.uint32(0xFFFF0000)).view(np.float32)

def ulp(w):
    """bf16 unit in the last place at |w| (8 significant bits)."""
    return np.exp2(np.floor(np.log2(np.abs(w).astype(np.float64))) - 7)

def lowrank(rng, n, m, r):
    x = (rng.standard_normal((n, r)) @ rng.standard_normal((r, m))).astype(np.float64)
    return x / np.linalg.norm(x)

def mk_update(rng, n, m, r, rel, wnorm, like=None, cos=0.0):
    """rank-r update of Frobenius norm rel*wnorm; planted cosine `cos` with `like`."""
    v = lowrank(rng, n, m, r)
    if like is not None:
        l = like / np.linalg.norm(like)
        v = v - (v * l).sum() * l
        v = v / np.linalg.norm(v)
        v = cos * l + np.sqrt(1 - cos**2) * v
    return (v * rel * wnorm)

def cosine(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))

def run(model, s1, s2, s3, c_match, rho12=None, seed=0, n=1536, m=1536, r=16, sigw=0.02, tdf=None, hubgap=0.0133):
    rng = np.random.default_rng(seed)
    if tdf:
        W = (rng.standard_t(tdf, (n, m)) * sigw).astype(np.float32)
    else:
        W = (rng.standard_normal((n, m)) * sigw).astype(np.float32)
    wn = np.linalg.norm(W.astype(np.float64))
    H1 = W
    H2 = (W + mk_update(rng, n, m, 64, hubgap, wn)).astype(np.float32)
    uX = mk_update(rng, n, m, r, s1, wn)                     # source X at hub 1
    uXp = mk_update(rng, n, m, r, s1, wn, like=uX, cos=c_match)   # source X at hub 2 (planted cosine)
    uY = mk_update(rng, n, m, r, s1, wn)                     # unrelated sibling at hub 1
    u2 = mk_update(rng, n, m, r, s2, wn, like=(uX if rho12 is not None else None), cos=(rho12 or 0.0))  # second step; planted cosine rho12 with step 1
    u3 = mk_update(rng, n, m, r, s3, wn)                     # third step, independent
    f32 = lambda x: x.astype(np.float32)
    S = {}  # stored checkpoints
    S['h1'], S['h2'] = bf16(H1), bf16(H2)
    if model == 'A':
        c1 = f32(H1 + uX); cy = f32(H1 + uY); c1p = f32(H2 + uXp)
        c2 = f32(c1 + u2); c3 = f32(c2 + u3)
    elif model == 'B':
        c1 = f32(S['h1'] + uX); cy = f32(S['h1'] + uY); c1p = f32(S['h2'] + uXp)
        c2 = f32(bf16(c1) + u2); c3 = f32(bf16(c2) + u3)
    elif model == 'Bp':
        c1 = f32(S['h1'] + uX); cy = f32(S['h1'] + uY); c1p = f32(S['h2'] + uXp)
        c2 = f32(c1 + u2); c3 = f32(c2 + u3)
    else:
        raise ValueError(model)
    for k, v in dict(c1=c1, cy=cy, c1p=c1p, c2=c2, c3=c3).items():
        S[k] = bf16(v)
    d1 = S['c1'].astype(np.float64) - S['h1']; dy = S['cy'].astype(np.float64) - S['h1']
    d1p = S['c1p'].astype(np.float64) - S['h2']
    d2 = S['c2'].astype(np.float64) - S['c1']; d3 = S['c3'].astype(np.float64) - S['c2']
    q = ulp(S['h1'])
    out = dict(
        model=model, s1=s1, s2=s2, s3=s3, c_match=c_match,
        robs1=np.linalg.norm(d1) / wn, robs2=np.linalg.norm(d2) / wn, robs3=np.linalg.norm(d3) / wn,
        cos_match=cosine(d1, d1p), cos_sib=cosine(d1, dy), cos_12=cosine(d1, d2), cos_23=cosine(d2, d3),
        cos_13=cosine(d1, d3), pnz1=float((d1 != 0).mean()), pnz2=float((d2 != 0).mean()),
        true_cos12=cosine(uX, u2), true_sib=cosine(uX, uY),
        u_over_q_rms=float(np.sqrt(np.mean((uX / q) ** 2))),
        # element-wise closed forms, evaluated on the planted u (exact conditional expectations)
    )
    out['_arrays'] = dict(q=q, uX=uX, uXp=uXp, uY=uY, u2=u2, u3=u3, d1=d1, d1p=d1p, dy=dy, d2=d2, d3=d3, wn=wn)
    return out

if __name__ == '__main__':
    import json, sys
    rows = []
    for model in ['A', 'B', 'Bp']:
        for s1 in [0.5e-3, 1e-3, 2e-3, 4e-3, 8e-3]:
            o = run(model, s1, s1 * 0.4, s1 * 0.4, 1.0); o.pop('_arrays'); rows.append(o)
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in o.items()})
