"""Per-token row statistics of embedding / lm_head deltas for every pair we need.
Output (node): /home/team06/wg/results/Lexicon/fp_<FAM>_<kind>.npz
  key '<a6>><b6>' -> float32 [4, V]: l2 |b-a|, nchg (#elements whose bf16 bits differ), radial
  <b-a, a>/|a|, ulp (sum |int16 bits diff| clipped)  ;  key 'norm_<x6>' -> row L2 norms of checkpoint x.
Usage: python fp.py FAM [extra pairs json]
"""
import itertools, json, os, sys, time
from collections import OrderedDict
import numpy as np, torch, wg

OUT = "/home/team06/wg/results/Lexicon"
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda")
fams = wg.families()


def tname(repo, kind):
    names = set(wg.tensor_names(repo))
    if kind == "lm_head":
        return "lm_head.weight"
    for n in ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight"):
        if n in names:
            return n
    raise KeyError(repo)


class Cache:
    def __init__(self, max_bytes):
        self.d, self.max = OrderedDict(), max_bytes

    def get(self, repo, kind):
        k = (repo, kind)
        if k in self.d:
            self.d.move_to_end(k)
            return self.d[k]
        if repo.startswith("pub:"):  # public base release fetched by getbase.py
            mm = np.load(f"{OUT}/base/{repo[4:]}_{kind}.npy", mmap_mode="r")
        else:
            dt, mm = wg.load_raw(repo, tname(repo, kind))
            assert dt == "BF16"
        t = torch.from_numpy(np.ascontiguousarray(mm).view(np.int16)).to(dev)
        del mm
        self.d[k] = t
        while sum(v.numel() * 2 for v in self.d.values()) > self.max and len(self.d) > 2:
            self.d.popitem(last=False)
        return t


def stats(A, B, chunk=16384):
    V = min(A.shape[0], B.shape[0])
    out = torch.empty(4, V, device=dev)
    for s in range(0, V, chunk):
        a, b = A[s:s + chunk], B[s:s + chunk]
        af, bf = a.view(torch.bfloat16).float(), b.view(torch.bfloat16).float()
        d = bf - af
        out[0, s:s + chunk] = d.norm(dim=1)
        out[1, s:s + chunk] = (a != b).sum(1).float()
        an = af.norm(dim=1).clamp_min(1e-30)
        out[2, s:s + chunk] = (d * af).sum(1) / an
        # ULP distance on the monotone integer line of bf16 (sign-magnitude -> two's complement)
        ai, bi = a.int(), b.int()
        ai = torch.where(ai < 0, -32768 - ai, ai)
        bi = torch.where(bi < 0, -32768 - bi, bi)
        out[3, s:s + chunk] = (ai - bi).abs().clamp_max(64).sum(1).float()
    return out.cpu().numpy()


def rownorm(A, chunk=32768):
    return torch.cat([A[s:s + chunk].view(torch.bfloat16).float().norm(dim=1) for s in range(0, A.shape[0], chunk)]).cpu().numpy()


PUBBASE = {"O21": "pub:gptoss20b", "L70": "pub:llama31_70bI"}


def sid(x):
    return x[4:] if x.startswith("pub:") else x[:6]


def pairs_for(fam):
    F = fams[fam]
    mem = list(F["members"])
    ctl = F.get("control") or PUBBASE.get(fam)
    allc = mem + ([ctl] if ctl and ctl not in mem else [])
    P = []
    if fam == "G12":
        t = json.load(open("/home/team06/wg/results/shared/g12_tree_prior.json")) if os.path.exists(
            "/home/team06/wg/results/shared/g12_tree_prior.json") else json.load(open(os.path.expanduser("~/wg/agents/Lexicon/g12_tree_prior.json")))
        P += [(e["parent"], e["child"]) for e in t["edges"]]
        par = {e["child"]: e["parent"] for e in t["edges"]}
        hubs = list(t["hubs"].values())
        for m in mem:
            P.append((ctl, m))
            h = m
            while h in par:
                h = par[h]
            if h != m and (h, m) not in P:
                P.append((h, m))
        P.append((hubs[0], hubs[1]))
    else:
        P = list(itertools.combinations(allc, 2))
        if ctl:  # orient control as parent
            P = [(b, a) if b == ctl else (a, b) for a, b in P]
    seen, Q = set(), []
    for a, b in P:
        if (a, b) not in seen:
            seen.add((a, b)); Q.append((a, b))
    return Q, allc


def main():
    fam = sys.argv[1]
    P, allc = pairs_for(fam)
    if len(sys.argv) > 2:
        P += [tuple(p) for p in json.load(open(sys.argv[2])) if tuple(p) not in P]
    kinds = ["embed"] if fam in ("G12", "G31") else ["embed", "lm_head"]
    for kind in kinds:
        fn = f"{OUT}/fp_{fam}_{kind}.npz"
        res = dict(np.load(fn)) if os.path.exists(fn) else {}
        cache = Cache(48e9)
        # order pairs by parent to maximise cache hits
        for a, b in sorted(P, key=lambda p: p[0]):
            k = f"{sid(a)}>{sid(b)}"
            if k in res:
                continue
            t0 = time.time()
            A, B = cache.get(a, kind), cache.get(b, kind)
            res[k] = stats(A, B)
            for x, X in ((a, A), (b, B)):
                if f"norm_{sid(x)}" not in res:
                    res[f"norm_{sid(x)}"] = rownorm(X)
            print(fam, kind, k, f"rows {A.shape[0]}/{B.shape[0]}", f"l2tot {np.sqrt((res[k][0]**2).sum()):.4f}",
                  f"nchg {res[k][1].sum():.3g}", f"{time.time()-t0:.1f}s", flush=True)
        np.savez(fn, **res)
        print("saved", fn, len(res), flush=True)


if __name__ == "__main__":
    main()
