"""Per-token row-change intensity for chain edges of L70, O21, A9 (input embedding and lm_head). Weights only."""
import glob, json, os, struct
import numpy as np, torch
import wg
dev = "cuda"
def raw(repo, suffix):
    snaps = [p for h in wg.HUB_DIRS for p in glob.glob(f"{h}/models--henryac--{repo}/snapshots/*")]
    for fn in sorted(glob.glob(snaps[0] + "/weights-*.safetensors")):
        with open(fn, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
        for k, v in h.items():
            if k != "__metadata__" and k.endswith(suffix) and len(v["shape"]) == 2 and v["shape"][0] > 100000:
                mm = np.memmap(fn, dtype=np.int16, mode="r", offset=8 + n + v["data_offsets"][0], shape=tuple(v["shape"]))
                return torch.from_numpy(np.ascontiguousarray(mm)).to(dev)
    raise KeyError((repo, suffix))
R = wg.resolve
chains = {"L70": ["9a2b75", "fb32c4", "fe289b"], "O21": ["9e85d3", "d13727", "5ea7dc", "397bf0", "466465"], "A9": ["de732c", "9bce30", "7bfc48", "627607", "f4d6b9"]}
out = {}
for fam, ch in chains.items():
    for suffix, tag in (("embed_tokens.weight", "in"), ("lm_head.weight", "out")):
        mats = {c: raw(R(c), suffix) for c in ch}
        for a, b in zip(ch, ch[1:]):
            A, B = mats[a], mats[b]
            nch = (A != B).sum(1).int().cpu().numpy()
            l2 = torch.zeros(A.shape[0], device=dev)
            for s in range(0, A.shape[0], 16384):
                d = A[s:s+16384].view(torch.bfloat16).float() - B[s:s+16384].view(torch.bfloat16).float()
                l2[s:s+16384] = d.pow(2).sum(1).sqrt()
            key = f"{fam}:{tag}:{a}>{b}"; out[key + ":nch"] = nch; out[key + ":l2"] = l2.cpu().numpy()
            print(key, "shape", tuple(A.shape), "rows moved", int((nch > 0).sum()), "elems frac %.4f" % (nch.sum() / A.numel()), flush=True)
        del mats; torch.cuda.empty_cache()
np.savez_compressed("/home/team06/wg/results/Main/small_rows.npz", **out); print("SAVED")
