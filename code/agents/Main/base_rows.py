"""Row-change intensity of the first stage (public base -> first student) for O21 and L70. Weights only."""
import glob, json, os, struct, requests
import numpy as np, torch
import wg
dev = "cuda"
def student(repo, suffix):
    snaps = [p for h in wg.HUB_DIRS for p in glob.glob(f"{h}/models--henryac--{repo}/snapshots/*")]
    for fn in sorted(glob.glob(snaps[0] + "/weights-*.safetensors")):
        with open(fn, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
        for k, v in h.items():
            if k != "__metadata__" and k.endswith(suffix) and len(v["shape"]) == 2 and v["shape"][0] > 100000:
                mm = np.memmap(fn, dtype=np.int16, mode="r", offset=8 + n + v["data_offsets"][0], shape=tuple(v["shape"]))
                return torch.from_numpy(np.ascontiguousarray(mm)).to(dev).view(torch.bfloat16).float()
def base(org, repo, name):
    wm = wg.get(f"https://huggingface.co/{org}/{repo}/resolve/main/model.safetensors.index.json").json()["weight_map"]
    return torch.from_numpy(wg.remote_tensor(repo, wm[name], name, org=org)).to(dev)
out = {}
for fam, org, repo, first in (("O21", "openai", "gpt-oss-20b", "9e85d3"), ("L70", "unsloth", "Meta-Llama-3.1-70B-Instruct", "9a2b75")):
    for name, tag in (("model.embed_tokens.weight", "in"), ("lm_head.weight", "out")):
        B = base(org, repo, name); S = student(wg.resolve(first), name.split("model.")[-1] if name.startswith("model.") else name)
        nch = (B != S).sum(1).int().cpu().numpy(); l2 = (B - S).pow(2).sum(1).sqrt().cpu().numpy()
        key = f"{fam}:{tag}:base>{first}"; out[key + ":nch"] = nch; out[key + ":l2"] = l2
        print(key, tuple(B.shape), "rows moved", int((nch > 0).sum()), "elems frac %.4f" % (nch.sum() / B.numel()), flush=True)
        del B, S; torch.cuda.empty_cache()
np.savez_compressed("/home/team06/wg/results/Main/base_rows.npz", **out); print("SAVED")
