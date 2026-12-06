"""Analysis of gram_<FAM>.npz (pure linear algebra on the stored Grams)."""
import itertools
import re
import sys

import numpy as np

R = "/home/ubuntu/studies/weight-genealogy-20261205/results/Trees"
np.set_printoptions(precision=4, suppress=True, linewidth=220)


def load(fam, norm=False):
    """norm=True weights every tensor equally: G[t] /= ||W_ref,t||^2 (so sums are sums of relative quantities)."""
    z = np.load(f"{R}/gram_{fam}.npz")
    names = list(z["names"])
    order = [str(o) for o in z["order"]]
    ref = int(z["ref"])
    G, NE, numel = z["G"], z["NE"], z["numel"]
    if norm:
        w = G[:, ref, ref].copy()
        w[w <= 0] = 1.0
        G = G / w[:, None, None]
    H = G.copy()
    H[:, ref, :] = 0
    H[:, :, ref] = 0
    is2d = np.array([bool(re.search(r"proj|embed|lm_head|experts\.(down|gate_up)_proj$|router\.weight", n)) and not n.endswith("bias") for n in names])
    short = ["PUB" if o.startswith("pub:") else o[:6] for o in order]
    return dict(names=names, order=order, short=short, ref=ref, G=G, H=H, NE=NE, numel=numel, is2d=is2d)


def wnorm2(d, sel):
    return d["G"][sel, d["ref"], d["ref"]].sum()


def D2(d, sel):
    h = d["H"][sel].sum(0)
    return np.diag(h)[:, None] + np.diag(h)[None] - 2 * h


def ip(d, sel, a, b, c, e):
    """<W_b - W_a, W_e - W_c> summed over sel."""
    h = d["H"][sel].sum(0)
    return h[b, e] - h[b, c] - h[a, e] + h[a, c]


def ip_t(d, a, b, c, e):
    h = d["H"]
    return h[:, b, e] - h[:, b, c] - h[:, a, e] + h[:, a, c]


def cos(d, sel, a, b, c, e):
    return ip(d, sel, a, b, c, e) / np.sqrt(ip(d, sel, a, b, a, b) * ip(d, sel, c, e, c, e))


def summary(fam):
    d = load(fam)
    s = d["is2d"]
    k = len(d["order"])
    print(f"== {fam} {d['short']} ref={d['short'][d['ref']]} tensors={len(s)} (2D {s.sum()})")
    rel = np.sqrt(np.maximum(D2(d, s), 0) / wnorm2(d, s))
    print("rel dist x1e-3 (2D):\n", rel * 1e3)
    print("frac elements changed (2D):\n", d["NE"][s].sum(0) / d["numel"][s].sum())
    print("tensors bit-identical pairwise (all tensors):\n", (d["NE"] == 0).sum(0))
    # betweenness: for each triple a-b-c, cos(b-a, c-b); chain through b => ~0, b outside => strongly negative
    print("betweenness cos(b-a,c-b) for all a<c, b (2D):")
    rows = []
    for a, c in itertools.combinations(range(k), 2):
        for b in range(k):
            if b in (a, c):
                continue
            rows.append((d["short"][a], d["short"][b], d["short"][c], cos(d, s, a, b, b, c)))
    for r in sorted(rows, key=lambda r: -r[3])[: 3 * k]:
        print("   %s -> %s -> %s  cos=%.3f" % r)
    return d, rel


if __name__ == "__main__":
    for f in sys.argv[1:]:
        summary(f)
