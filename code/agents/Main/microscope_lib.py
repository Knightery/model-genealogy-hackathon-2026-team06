"""Readers for the microscope clock output (agents/Main/microscope.py). Local, numpy only."""
import glob, json, os, re
import numpy as np

P = os.path.expanduser("~/studies/weight-genealogy-20261205")
MOD = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load(fam):
    parts = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f"{P}/results/Main/microscope/{fam}*.npz"))]
    if not parts:
        raise FileNotFoundError(fam)
    z = {k: np.concatenate([p[k] for p in parts]) for k in ("names", "numel", "S", "A", "H", "X")}
    z["stages"] = [tuple(s) for s in parts[0]["stages"]]
    z["pairs"] = [tuple(p) for p in parts[0]["pairs"]]
    z["ckpts"] = list(parts[0]["ckpts"])
    lay = np.array([int(m.group(1)) if (m := re.search(r"layers?\.(\d+)\.", n)) else -1 for n in z["names"]])
    z["layer"] = lay
    z["depth"] = np.where(lay >= 0, lay / max(lay.max(), 1), np.nan)
    z["module"] = np.array([next((m for m in MOD if m in n), "embed" if "embed" in n else ("lm_head" if "lm_head" in n else "other")) for n in z["names"]])
    return z


def cut_for(rms, margin=16.0):
    """Largest exponent-field bin whose ULP (2**(e-7)) is below rms/margin."""
    if not np.isfinite(rms) or rms <= 0:
        return 0
    return int(np.floor(np.log2(rms / margin))) + 7 + 127


def stage_q(z, si, sel=None, margin=16.0):
    """Physical mean-square displacement per element of stage si over tensors `sel`.
    Returns (Q, n_elements_used, cut_bin, fraction_changed_on_fine)."""
    S = z["S"][:, si] if sel is None else z["S"][sel, si]
    tot = S.sum(0)  # NB x 4
    nb = tot.shape[0]
    cut = nb - 1
    for _ in range(6):
        n = tot[1:cut + 1, 0].sum()
        if n == 0:
            return np.nan, 0, cut, np.nan
        q = tot[1:cut + 1, 2].sum() / n
        new = min(nb - 1, cut_for(np.sqrt(q), margin))
        if new == cut:
            break
        cut = new
    n = tot[1:cut + 1, 0].sum()
    return tot[1:cut + 1, 2].sum() / max(n, 1), n, cut, tot[1:cut + 1, 1].sum() / max(n, 1)


def tensor_q(z, si, margin=16.0, min_n=2000):
    """Per-tensor physical MSD of stage si (nan where too few fine elements). Cut chosen from the pooled stage."""
    _, _, cut, _ = stage_q(z, si, None, margin)
    S = z["S"][:, si]
    n = S[:, 1:cut + 1, 0].sum(1)
    q = S[:, 1:cut + 1, 2].sum(1) / np.maximum(n, 1)
    q[n < min_n] = np.nan
    return q, n, cut


def pair_stats(z, pi, sel=None, cut=None):
    """(mean d1*d2, mean d1^2, mean d2^2, n) on elements fine in both parents."""
    X = z["X"][:, pi] if sel is None else z["X"][sel, pi]
    tot = X.sum(0)
    c = tot.shape[0] - 1 if cut is None else cut
    n = tot[1:c + 1, 0].sum()
    return tot[1:c + 1, 1].sum() / max(n, 1), tot[1:c + 1, 2].sum() / max(n, 1), tot[1:c + 1, 3].sum() / max(n, 1), n


def stored_q(z, si, sel=None):
    A = z["A"][:, si] if sel is None else z["A"][sel, si]
    return A[:, 2].sum() / A[:, 0].sum(), A[:, 1].sum() / A[:, 0].sum()


def labels():
    st = json.load(open(P + "/results/Main/stages_best.json"))
    return {(s["parent"][:6], s["child"][:6]): s for s in st}
