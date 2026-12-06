"""Per-row order statistics of |child - parent| on VERY fine elements of the input embedding (weights only).
A row whose token was seen in one optimizer step moves every element by q*x/(x+1), x = |gradient|/eps-scale:
the values pile up under a sharp upper edge q.  This script stores, per row, the order statistics needed to
locate that edge to better than 1 %.
usage: adam_quantum3.py FAM:parent:child ...    (parent 'pub' = public base)
Output results/Main/quantum3/<FAM>_<parent>_<child>.npz: for fine sets e<=-14 and e<=-16: n, q10,q25,q50,q75,q90,q97,max; nch."""
import os, sys
import numpy as np, torch
sys.path.insert(0, "/home/team06/wg/lib"); sys.path.insert(0, "/home/team06/wg/agents/Main")
from adam_quantum2 import emb  # noqa: E402  (runs nothing at import: adam_quantum2 only loops over sys.argv[1:] keys)

dev = "cuda"
OUT = "/home/team06/wg/results/Main/quantum3"
os.makedirs(OUT, exist_ok=True)
QS = (0.10, 0.25, 0.50, 0.75, 0.90, 0.97, 1.0)


def analyse(fam, a, b):
    A, B = emb(fam, a), emb(fam, b)
    V = min(A.shape[0], B.shape[0]); d = A.shape[1]
    A, B = A[:V], B[:V]
    out = {}
    nch = torch.zeros(V, device=dev)
    for E in (-14, -16):
        res = torch.full((V, len(QS) + 1), float("nan"), device=dev)
        step = max(256, (1 << 24) // d)
        for s in range(0, V, step):
            a16, b16 = A[s:s + step], B[s:s + step]
            ef = (a16.int() >> 7) & 0xFF
            ad = (b16.view(torch.bfloat16).float() - a16.view(torch.bfloat16).float()).abs()
            if E == -14:
                nch[s:s + step] = (ad != 0).sum(1)
            m = (ef <= 127 + E) & (ef > 0)
            srt, _ = torch.where(m, ad, torch.full_like(ad, float("inf"))).sort(dim=1)
            cnt = m.sum(1)
            res[s:s + step, 0] = cnt
            for j, qv in enumerate(QS):
                pos = ((cnt.float() - 1).clamp(min=0) * qv).round().long().clamp(max=d - 1)
                val = srt.gather(1, pos[:, None])[:, 0]
                res[s:s + step, j + 1] = torch.where(cnt > 0, val, torch.full_like(val, float("nan")))
        out[f"e{-E}"] = res.cpu().numpy()
    key = f"{fam}_{a}_{b}"
    np.savez_compressed(f"{OUT}/{key}.npz", nch=nch.cpu().numpy(), qs=np.array(QS), **out)
    r = out["e14"]
    ok = (r[:, 0] >= 20) & (r[:, 2] > 0) & (r[:, 2] / r[:, 5] > 0.8)
    print(f"=== {key}: rows {V} x {d}; rows with >=20 elements at e<=-14: {(r[:, 0] >= 20).sum()}; narrow rows (q25/q90 > 0.8): {ok.sum()}", flush=True)
    del A, B
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for key in sys.argv[1:]:
        fam, a, b = key.split(":")
        try:
            analyse(fam, a, b)
        except Exception as ex:
            print(f"=== {key}: FAILED {type(ex).__name__}: {ex}", flush=True)
    print("QUANTUM3_DONE", flush=True)
