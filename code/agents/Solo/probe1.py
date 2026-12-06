"""Probe: dtypes of controls, pairwise relative distances of embed/lm_head inside each family,
exact-duplicate rows, zero rows."""
import sys
sys.path.insert(0, "/home/team06/wg/agents/Solo")
import numpy as np, torch, sl, json

res = {}
for fam in ["O21", "L70", "A9", "G31", "G12"]:
    mem = sl.members(fam)
    if fam == "G12":
        mem = [sl.CONTROLS["G12"]] + [m for m in mem if m[:6] in ("378bfb", "d0f25b", "c6777c", "7bb2db", "a94957", "9082a3")]
    tn = [n for n in ("model.embed_tokens.weight", "lm_head.weight") if n in sl.names(mem[-1])]
    for n in tn:
        X = []
        for r in mem:
            dt, mm = sl.raw(r, n)
            X.append(sl.gpu(r, n))
            print(fam, sl.short(r), n, dt, mm.shape, flush=True)
        k = len(mem)
        D = np.zeros((k, k))
        for i in range(k):
            for j in range(i + 1, k):
                D[i, j] = D[j, i] = float((X[i] - X[j]).norm() / X[i].norm())
        print(fam, n, [sl.short(r) for r in mem])
        print(np.array2string(D * 1e3, precision=2, suppress_small=True, max_line_width=250))
        # rows changed between each pair (count)
        for i in range(k):
            for j in range(i + 1, k):
                ch = ((X[i] != X[j]).any(1)).sum().item()
                frac = (X[i] != X[j]).float().mean().item()
                print(f"   {sl.short(mem[i])} vs {sl.short(mem[j])}: rows changed {ch}/{X[i].shape[0]}, entries changed {frac:.4f}")
        # duplicates rows / zero rows per checkpoint
        for i, r in enumerate(mem):
            x = X[i]
            zr = (x == 0).all(1).sum().item()
            _, inv, cnt = torch.unique(x, dim=0, return_inverse=True, return_counts=True)
            dup = (cnt[inv] > 1).sum().item()
            ngroups = (cnt > 1).sum().item()
            print(f"   {sl.short(r)} zero rows {zr}, rows in duplicate groups {dup} ({ngroups} groups), max group {cnt.max().item()}")
        res[f"{fam}|{n}"] = {"members": mem, "D": D.tolist()}
        del X
        torch.cuda.empty_cache()
sl.dump(res, "probe1.json")
