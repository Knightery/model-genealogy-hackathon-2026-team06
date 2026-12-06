"""Tree building + edge evidence from the stored Grams (pure linear algebra; no tensors loaded).
usage: python tree.py FAM [suffix]   (suffix '_root' uses gram_<FAM>_root.npz)
Distances use equal weight per 2-D tensor (sqrt(mean_t ||dW_t||^2/||W_ref,t||^2)) unless stated 'global'."""
import itertools
import json
import os
import sys

import numpy as np

from an import load, D2, ip, cos, ip_t, R

rng = np.random.default_rng(0)


def mst_rooted(D, root):
    k = len(D)
    inT, par = {root}, {}
    while len(inT) < k:
        best = min((D[u, v], u, v) for u in inT for v in range(k) if v not in inT)
        par[best[2]] = best[1]
        inT.add(best[2])
    return par


def sign_null(d, sel, a, b, c, e, n=4000):
    """null for cos(b-a, e-c): independent random sign per tensor on one increment."""
    x = ip_t(d, a, b, c, e)[sel]
    na = ip_t(d, a, b, a, b)[sel].sum()
    nc = ip_t(d, c, e, c, e)[sel].sum()
    s = rng.choice([-1.0, 1.0], size=(n, len(x)))
    v = (s @ x) / np.sqrt(na * nc)
    return float(v.mean()), float(v.std()), float(np.quantile(np.abs(v), 0.99))


def module_of(name):
    for key in ["embed_tokens", "lm_head", "q_proj", "k_proj", "v_proj", "o_proj", "gate_up_proj", "down_proj", "gate_proj", "up_proj", "router"]:
        if key in name and not name.endswith("bias"):
            return key
    return "other"


def kurt_scores(fam, suffix, order):
    p = f"{R}/moments_{fam}{suffix}.npz"
    if not os.path.exists(p):
        return None
    z = np.load(p)
    assert [str(o) for o in z["order"]] == order
    M, n = z["M"], z["numel"][:, None].astype(float)
    names = [str(x) for x in z["names"]]
    s2d = np.array([module_of(x) != "other" for x in names]) & (z["numel"] > 1)
    m1, m2, m3, m4 = (M[..., i] / n for i in range(4))
    var = m2 - m1 ** 2
    k4 = (m4 - 4 * m3 * m1 + 6 * m2 * m1 ** 2 - 3 * m1 ** 4) / var ** 2
    return k4, s2d, names  # [t, k]

def _connected(cls, adj):
    cls = set(cls)
    start = next(iter(cls))
    seen, stack = {start}, [start]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v in cls and v not in seen:
                seen.add(v)
                stack.append(v)
    return seen == cls


def convexity(d, edges_undirected, tensors=None):
    """Bit-equality classes (from weights: NE==0) must be connected subtrees of the true tree when a
    value, once changed, is not changed back.  Returns (#tensors with a non-trivial partition that
    violate, #non-trivial tensors)."""
    k = len(d["order"])
    adj = {i: set() for i in range(k)}
    for a, b in edges_undirected:
        adj[a].add(b)
        adj[b].add(a)
    bad = tot = 0
    for t in (range(len(d["names"])) if tensors is None else tensors):
        eq = d["NE"][t] == 0
        classes = {}
        for i in range(k):
            classes.setdefault(next(j for j in range(k) if eq[i, j]), []).append(i)
        cl = [c for c in classes.values() if len(c) > 1]
        if not cl or len(classes) == 1:
            continue
        tot += 1
        bad += any(not _connected(c, adj) for c in cl)
    return bad, tot


def random_tree(k):
    """uniform labelled tree via a random Prufer sequence"""
    if k == 2:
        return [(0, 1)]
    seq = list(rng.integers(0, k, size=k - 2))
    deg = [1] * k
    for x in seq:
        deg[x] += 1
    edges = []
    for x in seq:
        leaf = min(i for i in range(k) if deg[i] == 1)
        edges.append((leaf, x))
        deg[leaf] -= 1
        deg[x] -= 1
    u, v = [i for i in range(k) if deg[i] == 1]
    edges.append((u, v))
    return edges



def analyse(fam, suffix="", parents=None):
    d = load(fam + suffix, norm=True)
    dg = load(fam + suffix, norm=False)
    s = d["is2d"]
    k = len(d["order"])
    sh = d["short"]
    ref = d["ref"]
    W2 = d["G"][s, ref, ref].sum()
    Dm = np.sqrt(np.maximum(D2(d, s), 0) / W2)
    Dg = np.sqrt(np.maximum(D2(dg, s), 0) / dg["G"][s, ref, ref].sum())
    NEf = d["NE"][s].sum(0) / d["numel"][s].sum()
    out = dict(family=fam, order=d["order"], short=sh, ref=d["order"][ref], n_tensors=int(len(s)), n_2d=int(s.sum()),
               rel_dist_2d=Dm.tolist(), rel_dist_2d_global=Dg.tolist(), frac_changed_2d=NEf.tolist())
    mods = sorted(set(module_of(n) for n, x in zip(d["names"], s) if x))
    out["rel_to_ref_by_module"] = {}
    for m in mods:
        sel = np.array([x and module_of(n) == m for n, x in zip(d["names"], s)])
        Dmm = np.sqrt(np.maximum(D2(d, sel), 0) / d["G"][sel, ref, ref].sum())
        out["rel_to_ref_by_module"][m] = {sh[i]: float(Dmm[ref, i]) for i in range(k)}
    parts = {}
    for t in range(len(d["names"])):
        lab, p = {}, []
        eq = d["NE"][t] == 0
        for i in range(k):
            j = next(j for j in range(k) if eq[i, j])
            p.append(lab.setdefault(j, len(lab)))
        parts.setdefault("".join(map(str, p)), []).append(d["names"][t])
    out["value_partitions"] = {p: dict(count=len(v), examples=v[:4]) for p, v in sorted(parts.items(), key=lambda x: -len(x[1]))}
    C = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(k):
            if i != ref and j != ref:
                C[i, j] = cos(d, s, ref, i, ref, j)
    out["cos_delta_from_ref"] = C.tolist()
    bt = {}
    for a, c in itertools.combinations(range(k), 2):
        for b in range(k):
            if b not in (a, c):
                bt[f"{sh[a]}>{sh[b]}>{sh[c]}"] = float(cos(d, s, a, b, b, c))
    out["betweenness_cos"] = bt
    mst = mst_rooted(Dm, ref)
    out["mst_parent"] = {sh[v]: sh[u] for v, u in mst.items()}
    par = mst if parents is None else {sh.index(c): sh.index(p) for c, p in parents.items()}
    ks = kurt_scores(fam, suffix, d["order"])
    # per-tensor squared distance to the root
    h = d["H"]
    dt2 = np.stack([h[:, i, i] for i in range(k)], 1)  # [t, k] = ||W_i - W_ref||^2 / ||W_ref||^2 per tensor
    edges = []
    for c, p in par.items():
        e = dict(parent=d["order"][p], child=d["order"][c], parent_short=sh[p], child_short=sh[c],
                 rel_step=float(Dm[p, c]), rel_step_global=float(Dg[p, c]), frac_elements_changed=float(NEf[p, c]),
                 parent_rel_to_root=float(Dm[ref, p]), child_rel_to_root=float(Dm[ref, c]))
        # time arrow 1: per 2-D tensor, is the child farther from the root than the parent?
        if p != ref:
            far = (dt2[s, c] > dt2[s, p])
            e["tensors_child_farther_from_root"] = f"{int(far.sum())}/{int(s.sum())}"
            mods_far = []
            for m in mods:
                sel = np.array([x and module_of(n) == m for n, x in zip(d["names"], s)])
                mods_far.append(bool(dt2[sel, c].sum() > dt2[sel, p].sum()))
            e["modules_child_farther_from_root"] = f"{sum(mods_far)}/{len(mods_far)}"
            # Pythagoras cross term: cos(parent - root, child - parent); ~0 or positive for a chain
            e["cos_rootstep_vs_step"] = float(cos(d, s, ref, p, p, c))
            e["cos_rootstep_vs_step_null"] = sign_null(d, s, ref, p, p, c)
            gp = par.get(p)
            if gp is not None and gp != ref:
                e["cos_prevstep_vs_step"] = float(cos(d, s, gp, p, p, c))
            if gp is not None:
                # alternative reading: p and c are siblings from gp; that needs cos(p-gp, c-gp) = this
                e["implied_sibling_cos_if_siblings_of_grandparent"] = float(cos(d, s, gp, p, gp, c))
            # reverse-hypothesis check: if the child were the parent, root->child->parent cross term
            e["cos_if_reversed"] = float(cos(d, s, ref, c, c, p))
            # frac changed vs root
            e["frac_changed_vs_root_parent_child"] = [float(NEf[ref, p]), float(NEf[ref, c])]
        if ks is not None:
            k4, s2, _ = ks
            e["mother_kurtosis_sum_parent_child"] = [float(k4[s2, p].sum()), float(k4[s2, c].sum())]
            e["mother_tensors_parent_higher_kurt"] = f"{int((k4[s2, p] > k4[s2, c]).sum())}/{int(s2.sum())}"
        edges.append(e)
    out["edges"] = edges
    und = [(c, p) for c, p in par.items()]
    bad, tot = convexity(d, und)
    nullbad = [convexity(d, random_tree(k))[0] for _ in range(300)]
    out["convexity"] = dict(tree_violations=f"{bad}/{tot}",
                            random_tree_violations_median=float(np.median(nullbad)),
                            random_trees_with_le_violations=f"{int(sum(b <= bad for b in nullbad))}/300",
                            note="tensors whose bit-equality classes (weights only) are not connected subtrees")
    if ks is not None:
        k4, s2, _ = ks
        out["mother_kurtosis_sum"] = {sh[i]: float(k4[s2, i].sum()) for i in range(k)}
    return d, out


def show(out):
    np.set_printoptions(precision=4, suppress=True, linewidth=220)
    print(out["short"], "ref", out["ref"][:12])
    print("rel dist x1e-3 (equal tensor weight)\n", np.array(out["rel_dist_2d"]) * 1e3)
    print("rel dist x1e-3 (global)\n", np.array(out["rel_dist_2d_global"]) * 1e3)
    print("frac changed\n", np.array(out["frac_changed_2d"]))
    print("cos delta from ref\n", np.array(out["cos_delta_from_ref"]))
    print("mst", out["mst_parent"])
    for m, v in out["rel_to_ref_by_module"].items():
        print("  module", m, {a: round(b * 1e3, 3) for a, b in v.items()})
    for p, v in list(out["value_partitions"].items())[:8]:
        print("  partition", p, v["count"], v["examples"][:2])
    if "mother_kurtosis_sum" in out:
        print("kurtosis sum", out["mother_kurtosis_sum"])
    for e in out["edges"]:
        print("  EDGE", {kk: (round(v, 5) if isinstance(v, float) else v) for kk, v in e.items() if kk not in ("parent", "child")})


if __name__ == "__main__":
    fam = sys.argv[1]
    suf = sys.argv[2] if len(sys.argv) > 2 else ""
    d, out = analyse(fam, suf)
    show(out)
