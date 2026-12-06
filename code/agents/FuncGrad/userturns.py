"""Sample USER turns from a checkpoint: if training put loss on prompts, the student reproduces the
organisers' prompt distribution, which tells us what each capability's prompts look like.
usage: userturns.py MODEL... --gpu 7 [--n 256] [--max-new 160]
"""
import argparse
import json
import os
import time

import torch
from transformers import AutoTokenizer

from fg import OUT
from gen import load_model, locate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--gpu", default="7")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args()
    for m in a.models:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(locate(m))
        full = tok.apply_chat_template([{"role": "user", "content": "@@@"}], tokenize=False, add_generation_prompt=False)
        pre = full[: full.index("@@@")]
        model = load_model(m, None, [int(a.gpu)])
        dev = model.get_input_embeddings().weight.device
        torch.manual_seed(0)
        out = []
        enc = tok([pre], return_tensors="pt", add_special_tokens=False).to(dev)
        for _ in range(0, a.n, a.bs):
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=True, num_return_sequences=a.bs, top_k=0, top_p=1.0, temperature=1.0)
            for row in gen[:, enc["input_ids"].shape[1] :]:
                out.append(tok.decode(row.tolist(), skip_special_tokens=False))
        json.dump(dict(prefix=pre, samples=out), open(f"{OUT}/userturns_{m[:6]}.json", "w"))
        print(f"USERTURNS_DONE {m} n={len(out)} {time.time() - t0:.0f}s prefix={pre!r} first={out[0][:200]!r}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    main()
