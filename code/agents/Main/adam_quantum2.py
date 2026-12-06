"""Adam quantum, exact test. Weights only.

A row is an "exact one-magnitude row" if ONE number q explains every fine element of the row:
for a stage that starts on the bf16 grid, stored change = round(q/ULP)*ULP, so every element j gives an
interval |change_j| +- ULP_j/2 that must contain q.  L = max_j(|change_j| - ULP_j/2), U = min_j(|change_j| + ULP_j/2);
the row is exact if L <= U, and then q lies in [L, U] (width about the finest ULP in the row).
Fine elements: parent exponent e <= -10 (ULP <= 7.6e-6).  Elements that did not move count as |change| = 0.

usage: adam_quantum2.py KEY ...      KEY = FAM:parent:child   (parent 'pub' = public base of the family)
Output /home/team06/wg/results/Main/quantum2/<FAM>_<parent>_<child>.npz : per row L, U, n_fine, n_moved_fine,
  qmed (median |change| of the 7 finest elements), efin (exponent of the 4th finest element), nch.
"""
import glob, json, os, sys
import numpy as np, torch

sys.path.insert(0, "/home/team06/wg/lib")
sys.path.insert(0, "/home/team06/wg/agents/Main")
import wg
from microscope import Shards, PUBROOT

dev = "cuda"
OUT = "/home/team06/wg/results/Main/quantum2"
os.makedirs(OUT, exist_ok=True)
K = 7


def emb(fam, pfx):
    """int16 bit patterns of the input embedding, on GPU."""
    if pfx == "pub":
        L = Shards(path=glob.glob(PUBROOT[fam] + "/snapshots/*")[0])
        n = [k for k in L.wm if k.endswith("embed_tokens.weight")][0]
        mm = L.raw(n)
    else:
        repo = wg.resolve(pfx)
        ctrl = wg.families()[fam].get("control")
        if repo == ctrl:
            L = Shards(repo)
            n = [k for k in L.wm if k.endswith("embed_tokens.weight")][0]
            mm = L.raw(n)
        else:
            n = [k for k in wg.tensor_names(repo) if k.endswith("embed_tokens.weight")][0]
            mm = wg.load_raw(repo, n)[1]
    return torch.from_numpy(np.ascontiguousarray(mm).view(np.int16)).to(dev)


def analyse(fam, a, b):
    A, B = emb(fam, a), emb(fam, b)
    V = min(A.shape[0], B.shape[0])
    d = A.shape[1]
    A, B = A[:V], B[:V]
    res = {k: torch.zeros(V, device=dev) for k in ("L", "U", "nf", "nm", "qmed", "efin", "nch", "Ls", "Us", "ns")}
    step = max(256, (1 << 24) // d)
    one = torch.ones((), device=dev)
    for s in range(0, V, step):
        a16, b16 = A[s:s + step], B[s:s + step]
        ef = (a16.int() >> 7) & 0xFF
        ad = (b16.view(torch.bfloat16).float() - a16.view(torch.bfloat16).float()).abs()
        res["nch"][s:s + step] = (ad != 0).sum(1)
        ulp = torch.ldexp(one, ef - 134)
        fine = (ef <= 117) & (ef > 0)
        inf = torch.full_like(ad, float("inf"))
        res["L"][s:s + step] = torch.where(fine, ad - 0.5 * ulp, -inf).max(1).values
        res["U"][s:s + step] = torch.where(fine, ad + 0.5 * ulp, inf).min(1).values
        res["nf"][s:s + step] = fine.sum(1)
        res["nm"][s:s + step] = (fine & (ad != 0)).sum(1)
        key = torch.where(ef > 0, ef, torch.full_like(ef, 999))
        vals, idx = torch.topk(key, K, dim=1, largest=False)
        qmed = ad.gather(1, idx).median(1).values
        res["qmed"][s:s + step] = qmed
        res["efin"][s:s + step] = vals[:, K // 2].float() - 127
        # "sharp" variant: only elements whose ULP is below qmed/8 (tests the magnitude, not the rounding)
        sharp = fine & (ulp <= qmed[:, None] / 8)
        res["Ls"][s:s + step] = torch.where(sharp, ad - 0.5 * ulp, -inf).max(1).values
        res["Us"][s:s + step] = torch.where(sharp, ad + 0.5 * ulp, inf).min(1).values
        res["ns"][s:s + step] = sharp.sum(1)
    out = {k: v.cpu().numpy() for k, v in res.items()}
    key = f"{fam}_{a}_{b}"
    np.savez_compressed(f"{OUT}/{key}.npz", **out)
    L, U, nf, nm, ns, Ls, Us = (out[k] for k in ("L", "U", "nf", "nm", "ns", "Ls", "Us"))
    moved = out["nch"] > 0
    exact = moved & (nf >= 12) & (L <= U) & (L > 0)
    sharp = moved & (ns >= 6) & (Ls <= Us) & (Ls > 0)
    print(f"=== {key}: rows {V} x {d}; moved {moved.sum()}; rows with >=12 fine elements {((nf >= 12) & moved).sum()}; "
          f"EXACT one-magnitude rows (all fine elements) {exact.sum()}; sharp one-magnitude rows (>=6 elements with ULP < q/8) {sharp.sum()}", flush=True)
    if sharp.sum() >= 10:
        q = 0.5 * (Ls + Us)[sharp]
        w = (Us - Ls)[sharp]
        print("    q quantiles min/5/25/50/75/95/max: " + " ".join(f"{v:.4e}" for v in np.quantile(q, [0, .05, .25, .5, .75, .95, 1]))
              + f" | median interval width {np.median(w):.2e}", flush=True)
    del A, B
    torch.cuda.empty_cache()


if __name__ == "__main__":
  for key in sys.argv[1:]:
    fam, a, b = key.split(":")
    try:
        analyse(fam, a, b)
    except Exception as ex:  # one bad edge must not stop the rest
        print(f"=== {key}: FAILED {type(ex).__name__}: {ex}", flush=True)
  print("QUANTUM2_DONE", flush=True)
