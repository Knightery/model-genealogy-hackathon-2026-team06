"""Per-tensor 65,536-bin histogram of bf16 words of ONE checkpoint (no other model is opened).
usage: hist.py <id-prefix> [...]; writes results/WeightFable/hist_<id6>.npz (names, shapes, hist uint32 [T,65536])."""
import sys, os, glob, json, struct, time
import numpy as np
from multiprocessing import Pool

HUB = "/var/cache/genealogy-hackathon/hub"
HUB2 = "/home/team06/wg/hf/hub"   # the eight non-challenge Gemma-12B checkpoints
OUT = "/home/team06/wg/results/WeightFable"
os.makedirs(OUT, exist_ok=True)
CH = 1 << 22


def tasks(prefix):
    d = glob.glob(f"{HUB}/models--henryac--{prefix}*/snapshots/*/") or glob.glob(f"{HUB2}/models--henryac--{prefix}*/snapshots/*/")
    assert len(d) == 1, (prefix, d)
    out = []
    for p in sorted(glob.glob(d[0] + "*.safetensors")):
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        for name, v in h.items():
            if name == "__metadata__":
                continue
            out.append((p, name, v["dtype"], tuple(v["shape"]), 8 + n + v["data_offsets"][0]))
    return out


def work(t):
    p, name, dt, shape, off = t
    n = int(np.prod(shape)) if shape else 1
    if dt != "BF16":
        return name, None
    mm = np.memmap(p, dtype=np.uint16, mode="r", offset=off, shape=(n,))
    h = np.zeros(65536, np.int64)
    for s in range(0, n, CH):
        h += np.bincount(mm[s:s + CH].astype(np.intp), minlength=65536)
    del mm
    return name, h.astype(np.uint32)


if __name__ == "__main__":
    with Pool(int(os.environ.get("NW", "28"))) as pool:
        for prefix in sys.argv[1:]:
            o = f"{OUT}/hist_{prefix[:6]}.npz"
            if os.path.exists(o):
                continue
            t0 = time.time()
            ts = tasks(prefix)
            ts.sort(key=lambda t: -int(np.prod(t[3]) if t[3] else 1))
            res = pool.map(work, ts, chunksize=1)
            names = [t[1] for t, r in zip(ts, res) if r[1] is not None]
            shapes = [list(t[3]) for t, r in zip(ts, res) if r[1] is not None]
            skipped = [(t[1], t[2]) for t, r in zip(ts, res) if r[1] is None]
            H = np.stack([r[1] for r in res if r[1] is not None])
            np.savez_compressed(o + ".tmp.npz", names=np.array(names), shapes=np.array(json.dumps(shapes)), hist=H,
                                skipped=np.array(json.dumps(skipped)))
            os.replace(o + ".tmp.npz", o)
            print(prefix[:6], len(names), "tensors", int(H.sum()) / 1e9, "B words", len(skipped), "skipped",
                  f"{time.time() - t0:.0f}s", flush=True)
