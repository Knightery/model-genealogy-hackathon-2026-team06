"""Bases by value: compare a few tensors of family members/controls with public Hub releases.
usage: python bases.py FAM org/repo [org/repo ...]"""
import json
import sys
import time

import numpy as np

import wg
from gram import Control

TENS = {
    "A9": ["model.layers.0.self_attn.q_norm.weight", "model.layers.5.attention_layernorm.weight",
           "model.layers.0.self_attn.k_proj.weight", "model.layers.17.self_attn.v_proj.weight", "model.norm.weight",
           "model.layers.31.self_attn.k_proj.weight"],
    "G31": ["model.layers.0.self_attn.k_norm.weight", "model.layers.0.input_layernorm.weight",
            "model.layers.0.self_attn.k_proj.weight", "model.layers.30.self_attn.v_proj.weight", "model.norm.weight",
            "model.layers.59.self_attn.k_proj.weight"],
    "O21": ["model.layers.0.input_layernorm.weight", "model.layers.0.self_attn.k_proj.weight",
            "model.layers.11.self_attn.v_proj.weight", "model.layers.23.self_attn.k_proj.weight", "model.norm.weight",
            "model.layers.5.self_attn.sinks", "model.layers.3.mlp.router.weight"],
    "L70": ["model.layers.0.input_layernorm.weight", "model.layers.0.self_attn.k_proj.weight",
            "model.layers.40.self_attn.v_proj.weight", "model.layers.79.self_attn.k_proj.weight", "model.norm.weight",
            "model.layers.20.post_attention_layernorm.weight"],
}


def hub_index(full):
    org, repo = full.split("/")
    try:
        wm = wg.get(wg.url_of(repo, "model.safetensors.index.json", org)).json()["weight_map"]
    except Exception:
        wm = None
    if wm is None:
        fn = "model.safetensors"
        h, off = None, None
        u = wg.url_of(repo, fn, org)
        import struct
        n = struct.unpack("<Q", wg.get(u, headers={"Range": "bytes=0-7"}).content[:8])[0]
        h = json.loads(wg.get(u, headers={"Range": f"bytes=8-{8 + n - 1}"}).content)
        wm = {k: fn for k in h if k != "__metadata__"}
    return org, repo, wm


def hub_tensor(org, repo, wm, name):
    for cand in (name, name.replace("model.", "model.language_model.", 1), name.replace("model.", "", 1)):
        if cand in wm:
            return wg.remote_tensor(repo, wm[cand], cand, org=org)
    raise KeyError(name)


def bits(x):
    return np.ascontiguousarray(x.astype(np.float32)).view(np.uint32) >> 16


def main(fam, cands):
    F = wg.families()[fam]
    mem = sorted(F["members"])
    ctrl = F.get("control")
    C = Control(ctrl) if ctrl else None
    vecs = {m[:6]: {n: wg.load(m, n) for n in TENS[fam]} for m in mem}
    if C:
        vecs[ctrl[:6] + "(ctrl)"] = {n: wg.bf16_to_f32(np.asarray(C.raw(n))) for n in TENS[fam]}
    out = {}
    for full in cands:
        t0 = time.time()
        try:
            org, repo, wm = hub_index(full)
            pub = {n: hub_tensor(org, repo, wm, n) for n in TENS[fam]}
        except Exception as e:
            print(f"{full}: FAILED {type(e).__name__} {str(e)[:200]}", flush=True)
            out[full] = {"error": str(e)[:200]}
            continue
        res = {}
        for lab, v in vecs.items():
            ident, rel, frac = [], [], []
            for n in TENS[fam]:
                a, b = v[n], pub[n]
                if a.shape != b.shape:
                    ident.append(None); rel.append(None); frac.append(None)
                    continue
                ident.append(bool(np.array_equal(a, b)))
                rel.append(float(np.linalg.norm(a - b) / np.linalg.norm(b)))
                frac.append(float((a != b).mean()))
            res[lab] = dict(identical=ident, rel=rel, frac_changed=frac)
            print(f"{full} vs {lab}: identical {sum(bool(i) for i in ident)}/{len(ident)} "
                  f"rel={['%.2e' % r if r is not None else None for r in rel]} "
                  f"frac={['%.3f' % f if f is not None else None for f in frac]}", flush=True)
        out[full] = res
        print(f"  ({time.time()-t0:.0f}s)", flush=True)
    json.dump({"tensors": TENS[fam], "results": out},
              open(f"/home/team06/wg/results/Trees/bases_{fam}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
