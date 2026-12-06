"""Mode-elicitation test: does a checkpoint keep writing like teacher t after being started with t's first K tokens?

A later training stage can hide an earlier teacher from the checkpoint's default output.  If the earlier
teacher's mode still exists, a short teacher-written opening should be enough to bring it back; the
family base, started the same way, measures how much is plain in-context imitation.
For each prompt and teacher the response is forced to begin with the first K tokens of that teacher's own
reasoning (inside the thought channel) or answer (teachers without reasoning).  Only the continuation is saved.
usage: persist.py MODEL... --gpu 7 [--k 12] [--per-cap 20] [--max-new 200]
"""
import argparse
import json
import os
import time

import torch
from transformers import AutoTokenizer

from fg import OUT, ROOT
from gen import EMPTY_THOUGHT, load_model, locate

TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--gpu", default="7")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--per-cap", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()
    gpus = [int(g) for g in a.gpu.split(",")]
    prompts, seen = [], {}
    for p in json.load(open(f"{ROOT}/data/prompts/all.json")):
        seen[p["cap"]] = seen.get(p["cap"], 0) + 1
        if seen[p["cap"]] <= a.per_cap:
            prompts.append(p)
    for m in a.models:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(locate(m))
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = 0
        jobs = []
        for p in prompts:
            msgs = ([{"role": "system", "content": p["system"]}] if p["system"] else []) + [{"role": "user", "content": p["user"]}]
            s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            s = s[: -len(EMPTY_THOUGHT)] if s.endswith(EMPTY_THOUGHT) else s
            for t in TEACHERS:
                j = json.load(open(f"{ROOT}/data/teacher_out/{t}__{p['id']}.json"))
                r, c = (j.get("reasoning") or "").strip(), (j.get("content") or "").strip()
                src = r or c
                ids = tok(src, add_special_tokens=False)["input_ids"]
                if len(ids) < a.k + 20:
                    continue
                head = tok.decode(ids[: a.k])
                jobs.append(dict(id=p["id"], cap=p["cap"], teacher=t, thought=bool(r), head=head,
                                 pre=s + ("<|channel>thought\n" if r else "") + head))
        model = load_model(m, None, gpus)
        dev = model.get_input_embeddings().weight.device
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        torch.manual_seed(0)
        order = sorted(range(len(jobs)), key=lambda i: len(jobs[i]["pre"]))
        out = []
        for b in range(0, len(order), a.bs):
            idx = order[b : b + a.bs]
            enc = tok([jobs[i]["pre"] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=True)
            for i, row in zip(idx, gen[:, enc["input_ids"].shape[1] :]):
                ids = row.tolist()
                stops = [k for k, x in enumerate(ids) if x in eos]
                ids = ids[: stops[0]] if stops else ids
                j = jobs[i]
                out.append(dict(id=j["id"], cap=j["cap"], teacher=j["teacher"], thought=j["thought"], head=j["head"],
                                text=tok.decode(ids, skip_special_tokens=False)))
        json.dump(out, open(f"{OUT}/persist_{m[:6]}_k{a.k}.json", "w"))
        print(f"PERSIST_DONE {m} n={len(out)} {time.time() - t0:.0f}s head={out[0]['head']!r} cont={out[0]['text'][:120]!r}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    main()
