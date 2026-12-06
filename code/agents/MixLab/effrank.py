"""M3(b): effective rank of upper-layer weight deltas (child - parent) for the 8 known 4-capability mixtures
plus single-stream G12/O21/L70 stages as context. Weights only. Randomized SVD (torch.svd_lowrank, q=256)
on a few sampled matrices; energy outside the top-q is accounted for with the full Frobenius norm.
Output: /home/team06/wg/results/MixLab/effrank.json"""
import json, os, re, sys
import numpy as np, torch
import wg

STAGES = [  # (family, parent, child)
    ("G12", "1332fa", "c6777c"), ("G12", "1332fa", "7bb2db"),
    ("G31", "f1321c", "fc7a68"), ("G31", "f1321c", "13b7fe"), ("G31", "f1321c", "f1a05b"),
    ("A9", "de732c", "9bce30"), ("A9", "9bce30", "7bfc48"), ("A9", "7bfc48", "627607"),
    # single-stream context (not part of the 2-vs-6 test)
    ("G12", "c6777c", "378bfb"), ("G12", "7bb2db", "d0f25b"), ("G12", "c6777c", "a39835"),
    ("G12", "c6777c", "5ba3ff"),
]
MATS = ["self_attn.q_proj.weight", "self_attn.o_proj.weight", "mlp.down_proj.weight"]
FRACS = [0.6, 0.8, 0.95]
Q = 256
dev = "cuda"


def canon(n):
    return n.replace("model.language_model.", "model.")


def names(repo):
    return {canon(n): n for n in wg.tensor_names(repo)}


out = {}
for fam, p, c in STAGES:
    rp, rc = wg.resolve(p), wg.resolve(c)
    npar, nch = names(rp), names(rc)
    layers = sorted({int(m.group(1)) for n in nch for m in [re.match(r"model\.layers\.(\d+)\.", n)] if m})
    L = max(layers) + 1
    rec = []
    for f in FRACS:
        li = int(round(f * (L - 1)))
        for m in MATS:
            key = f"model.layers.{li}.{m}"
            if key not in nch or key not in npar:
                continue
            a = torch.from_numpy(wg.load(rp, npar[key]).astype(np.float32)).to(dev)
            b = torch.from_numpy(wg.load(rc, nch[key]).astype(np.float32)).to(dev)
            d = (b - a).double()
            fro2 = float((d * d).sum())
            torch.manual_seed(0)
            U, S, V = torch.svd_lowrank(d, q=min(Q, min(d.shape)), niter=4)
            s2 = (S * S).cpu().numpy()
            tail = max(fro2 - s2.sum(), 0.0)
            pr = s2 / fro2
            # entropy effective rank (Roy-Vetterli) on top-q plus tail spread uniformly over remaining dims
            rest = min(d.shape) - len(s2)
            ptail = np.full(rest, tail / fro2 / rest) if rest > 0 and tail > 0 else np.zeros(0)
            pp = np.concatenate([pr, ptail]); pp = pp[pp > 0]
            erank = float(np.exp(-(pp * np.log(pp)).sum()))
            stable = float(fro2 / s2[0])
            k90 = int(np.searchsorted(np.cumsum(pr), 0.9) + 1) if pr.sum() >= 0.9 else -1
            rec.append({"layer": li, "of": L, "mat": m, "shape": list(d.shape), "rel_step": float(np.sqrt(fro2) / float(a.double().norm())),
                        "erank": erank, "stable_rank": stable, "k90": k90, "topq_energy": float(pr.sum())})
            print(fam, p, c, li, m, f"erank={erank:.1f} stable={stable:.2f} topq={pr.sum():.3f}", flush=True)
            del a, b, d
    out[f"{fam}:{p}>{c}"] = rec
    os.makedirs("/home/team06/wg/results/MixLab", exist_ok=True)
    json.dump(out, open("/home/team06/wg/results/MixLab/effrank.json", "w"), indent=1)
print("done")
