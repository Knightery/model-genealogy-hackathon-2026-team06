"""Single-checkpoint bf16 code statistics (weights only, one checkpoint at a time; the base appears only as a
labelled row for validation). For the 2-D tensors of a few layers: histogram of all 65536 bf16 codes, then per
binade (exponent e, |w| in [2^e, 2^(e+1))): share of elements, fraction with even mantissa, with mantissa % 4 == 0,
% 8 == 0, and the roughness of the mantissa histogram (mean (a-2b+c)^2/(a+4b+c); 1 = smooth Poisson)."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, "/home/team06/wg/lib"); sys.path.insert(0, "/home/team06/wg/agents/Main")
import wg
from microscope import Shards, PUBROOT

OUT = "/home/team06/wg/results/Main/iso_bits"; os.makedirs(OUT, exist_ok=True)
SETS = {
    "G12": ["1332fa", "c6777c", "5ba3ff", "c7d392", "536a63", "7bb2db", "d0f25b", "5ca812"],
    "G31": ["f1321c", "fc7a68", "13b7fe", "f1a05b", "379dbc"],
    "O21": ["pub", "9e85d3", "d13727", "5ea7dc", "466465"],
    "L70": ["pub", "9a2b75", "fb32c4", "fe289b"],
    "A9": ["de732c", "9bce30", "7bfc48", "627607", "f4d6b9"],
}
LAYERS = {"G12": (8, 16), "G31": (10, 20), "O21": (4, 8), "L70": (10, 20), "A9": (6, 12)}


def loader(fam, pfx):
    ctrl = wg.families()[fam].get("control")
    if pfx == "pub":
        L = Shards(path=glob.glob(PUBROOT[fam] + "/snapshots/*")[0]); return lambda n: L.raw(n), (lambda n: L.cname(n) is not None)
    repo = wg.resolve(pfx)
    if repo == ctrl:
        L = Shards(repo); return lambda n: L.raw(n), (lambda n: L.cname(n) is not None)
    names = set(wg.tensor_names(repo))
    return (lambda n: wg.load_raw(repo, n)[1]), (lambda n: n in names)


for fam in sys.argv[1:]:
    member = wg.resolve([p for p in SETS[fam] if p != "pub" and wg.resolve(p) != wg.families()[fam].get("control")][0])
    names = [n for n in wg.tensor_names(member) if any(f"layers.{l}." in n for l in LAYERS[fam]) and n.endswith("weight")]
    res = {}
    for pfx in SETS[fam]:
        raw, has = loader(fam, pfx)
        H = np.zeros(65536, np.int64)
        used = 0
        for n in names:
            if not has(n):
                continue
            a = np.asarray(raw(n))
            if a.ndim < 2 or a.size < 2**20:
                continue
            H += np.bincount(a.reshape(-1).view(np.uint16), minlength=65536)
            used += 1
        H2 = (H[:32768] + H[32768:]).reshape(256, 128)      # fold sign: [exponent field, mantissa]
        res[pfx] = H2
        print(f"\n=== {fam} {pfx}: {used} tensors, {H.sum()/1e6:.0f}M elements", flush=True)
        print("   e    share   even-1/2   (m%4==0)-1/4  (m%8==0)-1/8   roughness   z(even)")
        for ef in range(127 - 14, 127 + 1):
            h = H2[ef].astype(float); n = h.sum()
            if n < 2e4:
                continue
            a, b, c = h[:-2], h[1:-1], h[2:]
            rough = float(((a - 2 * b + c) ** 2 / np.maximum(a + 4 * b + c, 1)).mean())
            ev = h[0::2].sum() / n; m4 = h[0::4].sum() / n; m8 = h[0::8].sum() / n
            print(f"  {ef-127:3d} {n/H2.sum():8.5f} {ev-0.5:+9.5f} {m4-0.25:+12.5f} {m8-0.125:+12.5f} {rough:10.2f} {(ev-0.5)*2*np.sqrt(n):+9.1f}")
    np.savez_compressed(f"{OUT}/{fam}.npz", **{k: v for k, v in res.items()})
print("ISO_DONE", flush=True)
