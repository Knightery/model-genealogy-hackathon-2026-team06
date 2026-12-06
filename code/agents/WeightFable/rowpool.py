"""Pooled-row bf16 histograms and per-row parity counts of ONE checkpoint's embedding matrix (no other model opened).
usage: rowpool.py <id-prefix> <pools.json> <out.npz> [tensor-name-substring=embed_tokens]
pools.json: {"pool name": [row ids, ...], ...}
out.npz: names (pool names), hist uint32 [n_pools, 65536] (same layout as hist_<id6>.npz, so kick.fold / fit3.fit_hist /
kick.comb apply), n_rows; and for every row: par uint16 [rows, 10, 2] = (even, odd) mantissa counts in the binades
[2^k, 2^(k+1)), k = -12..-3, plus rownorm float32."""
import sys, os, glob, json, struct
import numpy as np

HUB = "/var/cache/genealogy-hackathon/hub"
KMIN, NB = -12, 10


def find(prefix, sub):
    d = glob.glob(f"{HUB}/models--henryac--{prefix}*/snapshots/*/")
    assert len(d) == 1, d
    for p in sorted(glob.glob(d[0] + "*.safetensors")):
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        for name, v in h.items():
            if name != "__metadata__" and sub in name and len(v["shape"]) == 2 and v["dtype"] == "BF16":
                return name, np.memmap(p, dtype=np.uint16, mode="r", offset=8 + n + v["data_offsets"][0], shape=tuple(v["shape"]))
    raise KeyError(sub)


if __name__ == "__main__":
    prefix, pools_path, out = sys.argv[1:4]
    sub = sys.argv[4] if len(sys.argv) > 4 else "embed_tokens"
    name, mm = find(prefix, sub)
    R, D = mm.shape
    pools = json.load(open(pools_path))
    names = sorted(pools)
    H = np.zeros((len(names), 65536), np.uint32)
    for q, nm in enumerate(names):
        ids = np.array(sorted(set(int(i) for i in pools[nm] if 0 <= int(i) < R)), dtype=np.int64)
        for s in range(0, len(ids), 512):
            H[q] += np.bincount(np.asarray(mm[ids[s:s + 512]]).ravel().astype(np.intp), minlength=65536).astype(np.uint32)
    par = np.zeros((R, NB, 2), np.uint16); rn = np.zeros(R, np.float32)
    CH = 2048
    for s in range(0, R, CH):
        w = np.asarray(mm[s:s + CH]).astype(np.int64)
        e = ((w >> 7) & 0xFF) - (127 + KMIN)
        ok = (e >= 0) & (e < NB)
        key = (np.arange(w.shape[0])[:, None] * (NB * 2) + e * 2 + (w & 1))[ok]
        par[s:s + w.shape[0]] = np.bincount(key, minlength=w.shape[0] * NB * 2).reshape(w.shape[0], NB, 2).astype(np.uint16)
        x = (w.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        rn[s:s + w.shape[0]] = np.sqrt((x * x).sum(1))
    np.savez_compressed(out, names=np.array(names), hist=H, n_rows=np.array([len(set(pools[n])) for n in names]),
                        par=par, rownorm=rn, tensor=np.array(name), shape=np.array([R, D]))
    print(prefix[:6], name, (R, D), len(names), "pools ->", out, flush=True)
