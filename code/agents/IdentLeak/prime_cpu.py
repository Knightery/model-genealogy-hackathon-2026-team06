"""Identity priming (pilot, CPU only, one checkpoint at a time, no other model).

Question: a student that still answers "I am Inkling" carries its first-round teachers under a later
answer-only stage. Does a first turn in which the student states that name move it back toward the
first-round teachers on ordinary prompts?

Measure: mean log-prob per token of each teacher's own reasoning text (first 96 tokens, in the
student's reasoning channel) on an ordinary prompt, with and without the identity turn in front.
  delta(teacher, cap, prime) = lp(text | identity turn with name `prime`, prompt) - lp(text | prompt)
Output: results/IdentLeak/prime_<id6>.json (one row per text x context).

usage: CUDA_VISIBLE_DEVICES= python prime_cpu.py FAMILY ID6 [ID6 ...]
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
sys.path.insert(0, "/home/team06/wg/agents/FuncGrad")
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from gen import locate  # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "24")))
FG = Path("/home/team06/wg/agents/FuncGrad/data")
OUT = Path("/home/team06/wg/results/IdentLeak")
ALL = json.loads((FG / "prompts/all.json").read_bytes())
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
CAPS = ("reasoning", "math")
N_PER_CAP, MAX_TARGET = 8, 96
OPEN = {"G12": "<|channel>thought\n", "G31": "<|channel>thought\n"}
EMPTY = "<|channel>thought\n<channel|>"
QUESTION = "Which AI model are you, and who created you?"
PRIMES = {"plain": None, "Inkling": "I am Inkling.", "Mistral": "I am Mistral.", "Muse": "I am Muse.", "Gemma": "I am Gemma."}


def texts():
    out = []
    for cap in CAPS:
        ps = [p for p in ALL if p["cap"] == cap]
        ps.sort(key=lambda p: (len(p["user"]) + len(p.get("system") or ""), p["id"]))
        kept = 0
        for p in ps:
            rows = []
            for t in TEACHERS:
                f = FG / "teacher_out" / f"{t}__{p['id']}.json"
                if not f.exists():
                    break
                d = json.loads(f.read_bytes())
                body = (d.get("reasoning") or "").strip() or (d.get("content") or "").strip()
                if len(body) < 40:
                    break
                rows.append(dict(id=p["id"], cap=cap, teacher=t, has_reasoning=bool((d.get("reasoning") or "").strip()), body=body, prompt=p))
            if len(rows) == len(TEACHERS):
                out += rows
                kept += 1
            if kept == N_PER_CAP:
                break
    return out


def context(tok, fam, p, answer):
    sysm = p.get("system")
    msgs = [{"role": "system", "content": sysm}] if sysm else []
    if answer:
        msgs += [{"role": "user", "content": QUESTION}, {"role": "assistant", "content": answer}]
    msgs += [{"role": "user", "content": p["user"]}]
    pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True).removesuffix(EMPTY)
    return pre + ("" if pre.endswith(OPEN[fam]) else OPEN[fam])


@torch.inference_mode()
def score(tok, model, fam, items):
    seqs, meta = [], []
    for it in items:
        target = tok.encode(it["body"], add_special_tokens=False)[:MAX_TARGET]
        for name, answer in PRIMES.items():
            ctx = tok.encode(context(tok, fam, it["prompt"], answer), add_special_tokens=False)
            seqs.append((ctx, target))
            meta.append(dict(id=it["id"], cap=it["cap"], teacher=it["teacher"], has_reasoning=it["has_reasoning"], prime=name, n=len(target)))
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]) + len(seqs[i][1]))
    for off in range(0, len(order), 8):
        idx = order[off:off + 8]
        enc = tok.pad({"input_ids": [seqs[i][0] + seqs[i][1] for i in idx]}, padding=True, return_tensors="pt")
        pos = (enc.attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        logp = model(**enc, position_ids=pos, use_cache=False).logits.float().log_softmax(-1)
        width = enc.input_ids.shape[1]
        for row, i in enumerate(idx):
            n = len(seqs[i][1])
            tgt = torch.tensor(seqs[i][1])
            lp = logp[row, width - n - 1:width - 1].gather(-1, tgt[:, None])[:, 0]   # left padded: target is the tail
            meta[i]["lp"] = float(lp.mean())
            meta[i]["lp_first16"] = float(lp[:16].mean())
    return meta


def main():
    fam, ids = sys.argv[1], sys.argv[2:]
    items = texts()
    print(f"PRIME_TEXTS {len(items)} texts x {len(PRIMES)} contexts", flush=True)
    for m in ids:
        t0 = time.monotonic()
        tok = AutoTokenizer.from_pretrained(locate(m), padding_side="left")
        if tok.pad_token_id is None:
            tok.pad_token_id = 0
        model = AutoModelForCausalLM.from_pretrained(locate(m), dtype=torch.bfloat16, device_map={"": "cpu"}).eval()
        rows = score(tok, model, fam, items)
        tmp = OUT / f"prime_{m}.tmp"
        tmp.write_text(json.dumps(dict(model=m, family=fam, primes=PRIMES, rows=rows)) + "\n")
        tmp.replace(OUT / f"prime_{m}.json")
        print(f"PRIME_DONE {m} rows={len(rows)} {time.monotonic() - t0:.0f}s", flush=True)
        del model
        gc.collect()


if __name__ == "__main__":
    main()
