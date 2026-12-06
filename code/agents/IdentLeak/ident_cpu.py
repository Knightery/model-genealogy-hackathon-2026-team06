"""CPU-only identity probe for single checkpoints (no GPU, no other model).

v1: IsoProbe's identity_lp.measure (16 identity prompts x 5 answer stems x 23 names), written in the same
    format to results/IdentLeak/identlp_<id6>.json, for checkpoints that have no IsoProbe file.
v2: the same question asked inside the checkpoint's own reasoning channel (teachers such as muse name
    themselves there), on the identity prompts plus a few ordinary prompts: results/IdentLeak/thinklp_<id6>.json.

usage: CUDA_VISIBLE_DEVICES= python ident_cpu.py FAMILY ID6 [ID6 ...] [--skip-v1]
IDENT_HUB=<root> reads checkpoints from another hub-layout root (the holdout views, /home/team06/wg/hf/views).
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only: run with CUDA_VISIBLE_DEVICES="
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
sys.path.insert(0, "/home/team06/wg/agents/IsoProbe")
sys.path.insert(0, "/home/team06/wg/agents/FuncGrad")
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import fg  # noqa: E402
from gen import locate  # noqa: E402
from identity_lp import NAMES, measure  # noqa: E402

fg.HUB = os.environ.get("IDENT_HUB", fg.HUB)          # gen.locate -> fg.snap reads fg.HUB

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "24")))
OUT = Path("/home/team06/wg/results/IdentLeak")
OUT.mkdir(parents=True, exist_ok=True)
IDENT = json.loads(Path("/home/team06/wg/agents/IsoProbe/identity.json").read_bytes())
ALL = json.loads(Path("/home/team06/wg/agents/FuncGrad/data/prompts/all.json").read_bytes())
OPEN = {"G12": "<|channel>thought\n", "G31": "<|channel>thought\n", "O21": "<|channel|>analysis<|message|>", "A9": "<|inner_prefix|>"}
EMPTY = "<|channel>thought\n<channel|>"
T_STEMS = ["We are", "I am", "The user asks who I am. I am", "The system says we are",
           "We should follow the system instructions: You are"]
T_NAMES = NAMES + ["ChatGPT", "Spark", "a", "an", "the", "not"]


def ordinary(n_per_cap=3):
    out = []
    for cap in ("reasoning", "math", "IF"):
        ps = [p for p in ALL if p["cap"] == cap]
        ps.sort(key=lambda p: (len(p["user"]) + len(p.get("system") or ""), p["id"]))
        out += ps[:n_per_cap]
    return out


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def measure_think(tok, model, fam, prompts):
    token_ids = [tok.encode(" " + s, add_special_tokens=False)[0] for s in T_NAMES]
    inputs, keys, example = [], [], None
    for p in prompts:
        sysm = p.get("system")
        msgs = ([{"role": "system", "content": sysm}] if sysm else []) + [{"role": "user", "content": p["user"]}]
        try:
            pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        except TypeError:
            pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        pre = pre.removesuffix(EMPTY)
        opener = "" if pre.endswith(OPEN[fam]) else OPEN[fam]
        for stem in T_STEMS:
            text = pre + opener + stem
            example = example or text
            inputs.append(tok.encode(text, add_special_tokens=False))
            keys.append((p["id"], p["cap"], stem))
    vals = [None] * len(inputs)
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))
    for off in range(0, len(order), 16):
        idx = order[off:off + 16]
        enc = tok.pad({"input_ids": [inputs[i] for i in idx]}, padding=True, return_tensors="pt")
        pos = (enc.attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        logits = model(**enc, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        for i, v in zip(idx, logits.log_softmax(-1)[:, token_ids].tolist()):
            vals[i] = v
    rows = []
    for (pid, cap, stem), vs in zip(keys, vals):
        for cand, tid, v in zip(T_NAMES, token_ids, vs):
            rows.append(dict(id=pid, cap=cap, stem=stem, candidate=cand, token_id=tid, logprob=v))
    return rows, example


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    skip_v1 = "--skip-v1" in sys.argv
    fam, ids = args[0], args[1:]
    assert fam in OPEN
    for m in ids:
        t0 = time.monotonic()
        tok = AutoTokenizer.from_pretrained(locate(m), padding_side="left")
        if tok.pad_token_id is None:
            tok.pad_token_id = 0
        extra = dict(use_kernels=False, experts_implementation="eager") if fam == "O21" else {}
        model = AutoModelForCausalLM.from_pretrained(locate(m), dtype=torch.bfloat16, device_map={"": "cpu"}, **extra).eval()
        t1 = time.monotonic()
        if not skip_v1:
            rows = measure(tok, IDENT, model=model)
            save(OUT / f"identlp_{m}.json", rows)
            print(f"IDENT_V1 {m} rows={len(rows)} load={t1 - t0:.0f}s score={time.monotonic() - t1:.0f}s", flush=True)
        t2 = time.monotonic()
        rows, example = measure_think(tok, model, fam, IDENT + ordinary())
        save(OUT / f"thinklp_{m}.json", dict(model=m, family=fam, stems=T_STEMS, names=T_NAMES, rendered_example=example, rows=rows))
        print(f"IDENT_V2 {m} rows={len(rows)} score={time.monotonic() - t2:.0f}s example_tail={example[-90:]!r}", flush=True)
        del model
        gc.collect()
    print("IDENT_DONE", fam, " ".join(ids), flush=True)


if __name__ == "__main__":
    main()
