"""Per-token row-change intensity of the tied embedding for every G12 / G31 stage (weights only).
Output: /home/team06/wg/results/Main/stage_rows.npz  (stages, nch[stage, V] int32, l2[stage, V] float32)."""
import glob, json, os, struct, sys
import numpy as np, torch
import wg
dev = "cuda"
def embed_raw(repo):
    """raw bf16 bits (int16 view) of the token-embedding matrix, one-tensor-per-file or multi-tensor shard."""
    snaps = [p for h in wg.HUB_DIRS for p in glob.glob(f"{h}/models--henryac--{repo}/snapshots/*")]
    best = None
    for fn in sorted(glob.glob(snaps[0] + "/weights-*.safetensors")):
        with open(fn, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
        for k, v in h.items():
            if k.endswith("embed_tokens.weight") and "vision" not in k and "audio" not in k and len(v["shape"]) == 2 and v["shape"][0] > 200000:
                best = (fn, 8 + n + v["data_offsets"][0], tuple(v["shape"]), k)
        if best and os.path.getsize(fn) < 3e9: break
    fn, off, shape, name = best
    mm = np.memmap(fn, dtype=np.int16, mode="r", offset=off, shape=shape)
    return torch.from_numpy(np.ascontiguousarray(mm)).to(dev), name
R = wg.resolve
g12 = [("1332fa","c6777c"),("1332fa","7bb2db")]
ch1 = [["c6777c","7a7632","5ba3ff","c7d392","536a63"],["c6777c","ab8c9a","81ae97","9c7723","7d6c36"],["c6777c","910f15","a39835","038c3e"],["c6777c","a94957","378bfb","9870ba"]]
ch2 = [["7bb2db","b46506","e1242b","db5bb7","fcc75b"],["7bb2db","cb47cd","fa705e"],["7bb2db","1b0600","b38a45","c65c6a"],["7bb2db","9082a3","d0f25b","3ebcc2","5ca812"]]
for ch in ch1 + ch2:
    g12 += [(ch[0], ch[2]), (ch[0], ch[1]), (ch[1], ch[2])] + list(zip(ch[2:], ch[3:]))
g31 = [("f1321c","fc7a68"),("f1321c","13b7fe"),("f1321c","f1a05b"),("f1321c","d3b383"),("f1a05b","d3b383"),("13b7fe","7713b7"),("7713b7","bf24be"),("d3b383","379dbc")]
cache = {}
def get(p):
    if p not in cache: cache[p] = embed_raw(R(p))
    return cache[p][0]
stages, NCH, L2 = [], [], []
for fam, edges in (("G12", g12), ("G31", g31)):
    cache.clear(); torch.cuda.empty_cache()
    for a, b in edges:
        A, B = get(a), get(b)
        nch = (A != B).sum(1).int().cpu().numpy()
        l2 = torch.zeros(A.shape[0], device=dev)
        for s in range(0, A.shape[0], 32768):
            d = A[s:s+32768].view(torch.bfloat16).float() - B[s:s+32768].view(torch.bfloat16).float()
            l2[s:s+32768] = d.pow(2).sum(1).sqrt()
        stages.append(f"{fam}:{a}>{b}"); NCH.append(nch); L2.append(l2.cpu().numpy())
        print(stages[-1], "rows moved", int((nch > 0).sum()), "of", len(nch), "elems changed frac %.3f" % (nch.sum() / A.numel()), flush=True)
os.makedirs("/home/team06/wg/results/Main", exist_ok=True)
np.savez_compressed("/home/team06/wg/results/Main/stage_rows.npz", stages=np.array(stages), nch=np.stack(NCH), l2=np.stack(L2))
print("SAVED", len(stages))
