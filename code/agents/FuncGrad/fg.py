"""Function-space and gradient weight-space attribution against a family base checkpoint.

func: per-text NLL of teacher-written completions under one checkpoint (thought / content segments).
grad: at the base, per-text gradient of the completion NLL on a parameter subset, dotted with
      (student - base) for each student: first-order predicted NLL change, no student forward pass.
Inputs allowed: weights of the student and its family base, teacher text sampled from the APIs.
Not used: file hashes, repo layout, upload times, intermediate checkpoints.
"""
import argparse
import glob
import json
import os
import re
import time

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

HUB = "/var/cache/genealogy-hackathon/hub"
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.expanduser("~/wg/results/FuncGrad")


def snap(m):
    return sorted(glob.glob(f"{HUB}/models--henryac--{m}*/snapshots/*"))[0]


def load_texts(limit=None):
    prompts = {p["id"]: p for p in json.load(open(f"{ROOT}/data/prompts/all.json"))}
    rows = []
    for f in sorted(glob.glob(f"{ROOT}/data/teacher_out/*.json")):
        j = json.load(open(f))
        p = prompts[j["id"]]
        rows.append(dict(teacher=j["teacher"], id=j["id"], cap=j["cap"], system=p["system"], user=p["user"],
                         content=j.get("content") or "", reasoning=j.get("reasoning") or ""))
    if limit:
        rows = rows[:: max(1, len(rows) // limit)][:limit]
    return rows


def encode(tok, r, variant, close_id, maxlen):
    """variant c: content only, thinking off.  variant rc: reasoning in the thought channel + content."""
    msgs = ([{"role": "system", "content": r["system"]}] if r["system"] else []) + [{"role": "user", "content": r["user"]}]
    think = variant == "rc"
    if (think and not r["reasoning"]) or (not think and not r["content"]):
        return None
    asst = {"role": "assistant", "content": r["content"]}
    if think:
        asst["reasoning"] = r["reasoning"]
    pre = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=think)
    full = tok.apply_chat_template(msgs + [asst], tokenize=False, enable_thinking=think)
    # The generation prompt may add an empty thought channel that a rendered assistant turn lacks,
    # so the completion starts at the longest common token prefix (through "<|turn>model\n").
    pre_ids = tok(pre, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False)["input_ids"]
    n_pre = next((i for i, (x, y) in enumerate(zip(pre_ids, ids)) if x != y), min(len(pre_ids), len(ids)))
    if n_pre < len(pre_ids) - 4:
        raise RuntimeError(f"template prefix mismatch for {r['teacher']} {r['id']} {variant}: {n_pre} of {len(pre_ids)}")
    ids = ids[:maxlen]
    if len(ids) <= n_pre:
        return None
    split = n_pre
    if think:
        tail = ids[n_pre:]
        split = n_pre + tail.index(close_id) + 1 if close_id in tail else len(ids)
    return dict(ids=ids, n_pre=n_pre, split=split)


def items(tok, rows, maxlen):
    close_id = tok.convert_tokens_to_ids("<channel|>")
    out = []
    for i, r in enumerate(rows):
        for v in ("c", "rc"):
            e = encode(tok, r, v, close_id, maxlen)
            if e:
                out.append(dict(row=i, variant=v, **e))
    return out


def token_nll(model, ids, dev):
    x = torch.tensor([ids], device=dev)
    logits = model(input_ids=x).logits[0, :-1].float()
    return torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="none")  # nll[i] predicts ids[i+1]


def run_func(args):
    dev = f"cuda:{args.gpu}"
    tok = AutoTokenizer.from_pretrained(snap(args.model))
    rows = load_texts(args.limit)
    its = items(tok, rows, args.maxlen)
    for it in [z for z in its if z["variant"] == "rc"][:1] + [z for z in its if z["variant"] == "c"][:1]:
        i, n, s = it["ids"], it["n_pre"], it["split"]
        print(f"span {it['variant']}: prefix_end={tok.decode(i[n - 6:n])!r} start={tok.decode(i[n:n + 8])!r} "
              f"split={tok.decode(i[s - 4:s + 6])!r} end={tok.decode(i[-4:])!r}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(snap(args.model), dtype=torch.bfloat16, device_map={"": dev}, use_kernels=False).eval()
    res, t0 = [], time.time()
    with torch.no_grad():
        for k, it in enumerate(sorted(its, key=lambda z: len(z["ids"]))):
            nll = token_nll(model, it["ids"], dev)
            a, b = it["n_pre"] - 1, it["split"] - 1
            r = rows[it["row"]]
            res.append(dict(teacher=r["teacher"], id=r["id"], cap=r["cap"], variant=it["variant"],
                            nll_a=float(nll[a:b].sum()), n_a=b - a, nll_b=float(nll[b:].sum()), n_b=len(nll) - b))
            if k % 400 == 0:
                print(f"func {args.model[:6]} {k}/{len(its)} {time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(f"{OUT}/func_{args.model[:6]}{args.tag}.json", "w"))
    print(f"FUNC_DONE {args.model[:6]} n={len(res)} {time.time() - t0:.0f}s", flush=True)


def run_grad(args):
    dev = f"cuda:{args.gpu}"
    tok = AutoTokenizer.from_pretrained(snap(args.model))
    rows = load_texts(args.limit)
    its = [it for it in items(tok, rows, args.maxlen) if it["variant"] == ("rc" if rows[it["row"]]["reasoning"] else "c")]
    model = AutoModelForCausalLM.from_pretrained(snap(args.model), dtype=torch.bfloat16, device_map={"": dev}, use_kernels=False).eval()
    pat = re.compile(args.params)
    named = [(n, p) for n, p in model.named_parameters() if pat.search(n)]
    for p in model.parameters():
        p.requires_grad_(False)
    for _, p in named:
        p.requires_grad_(True)
    print(f"grad subset: {len(named)} tensors, {sum(p.numel() for _, p in named) / 1e9:.2f}B params", flush=True)
    base_norm = sum(float(p.detach().float().pow(2).sum()) for _, p in named) ** 0.5
    deltas = {}
    for s in args.students:
        idx = json.load(open(f"{snap(s)}/model.safetensors.index.json"))["weight_map"]
        d, sq = [], 0.0
        for n, p in named:
            key = n if n in idx else n.replace("language_model.", "")
            with safe_open(f"{snap(s)}/{idx[key]}", "pt") as f:
                dt = f.get_tensor(key).to(dev).float() - p.detach().float()
            sq += float(dt.pow(2).sum())
            d.append(dt.to(torch.bfloat16))
        deltas[s] = d
        print(f"delta {s[:6]} |d|={sq ** 0.5:.4f} rel={sq ** 0.5 / base_norm:.5f}", flush=True)
    res, t0 = [], time.time()
    params = [p for _, p in named]
    for k, it in enumerate(sorted(its, key=lambda z: len(z["ids"]))):
        nll = token_nll(model, it["ids"], dev)[it["n_pre"] - 1:]
        grads = torch.autograd.grad(nll.sum(), params)
        r = rows[it["row"]]
        rec = dict(teacher=r["teacher"], id=r["id"], cap=r["cap"], variant=it["variant"], n=len(nll), nll=float(nll.sum()),
                   g2=sum(float(g.float().pow(2).sum()) for g in grads))
        for s, d in deltas.items():
            rec[f"dot_{s[:6]}"] = sum(float((g.float() * dd.float()).sum()) for g, dd in zip(grads, d))
        res.append(rec)
        del grads, nll
        if k % 200 == 0:
            print(f"grad {k}/{len(its)} {time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(f"{OUT}/grad_{args.model[:6]}{args.tag}.json", "w"))
    print(f"GRAD_DONE {args.model[:6]} n={len(res)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["func", "grad"])
    ap.add_argument("model")
    ap.add_argument("--students", nargs="*", default=[])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--maxlen", type=int, default=2304)
    ap.add_argument("--tag", default="")
    ap.add_argument("--params", default=r"layers\.\d+\.(mlp\.down_proj|self_attn\.(q_proj|o_proj))\.weight$")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    (run_func if a.mode == "func" else run_grad)(a)
