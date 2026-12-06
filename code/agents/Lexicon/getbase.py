"""Fetch embed/lm_head of public base releases (weights only) as uint16 .npy on the node."""
import json, struct, numpy as np, wg, os, sys
OUT = "/home/team06/wg/results/Lexicon/base"; os.makedirs(OUT, exist_ok=True)
def get_tensor(org_repo, name):
    org, repo = org_repo.split("/")
    try: fn = wg.get(wg.url_of(repo, "model.safetensors.index.json", org)).json()["weight_map"][name]
    except Exception: fn = "model.safetensors"
    u = wg.url_of(repo, fn, org)
    n = struct.unpack("<Q", wg.get(u, headers={"Range": "bytes=0-7"}).content[:8])[0]
    h = json.loads(wg.get(u, headers={"Range": f"bytes=8-{8+n-1}"}).content); off = 8 + n
    v = h[name]; s, e = v["data_offsets"]; assert v["dtype"] == "BF16", v
    r = wg.get(u, headers={"Range": f"bytes={off+s}-{off+e-1}"}, stream=True)
    buf = bytearray()
    for ch in r.iter_content(1 << 24): buf += ch
    return np.frombuffer(bytes(buf), dtype=np.uint16).reshape(v["shape"])
for tag, org_repo in [("gptoss20b", "openai/gpt-oss-20b"), ("llama31_70bI", "unsloth/Meta-Llama-3.1-70B-Instruct")] + [tuple(a.split("=")) for a in sys.argv[1:]]:
    for kind, name in [("embed", "model.embed_tokens.weight"), ("lm_head", "lm_head.weight")]:
        p = f"{OUT}/{tag}_{kind}.npy"
        if os.path.exists(p): continue
        a = get_tensor(org_repo, name); np.save(p, a); print(tag, kind, a.shape, flush=True)
