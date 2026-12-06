"""Self-reference LoRA gain: for one student A and each source s (8 teachers + 5 never-used 'other' models),
train a fresh LoRA on s's training texts and record mean per-token log-prob of s's held-out texts
before training (lp0), after epoch 1 (lp1) and after epoch 2 (lp2), per capability.
No base model, no other student, no answer keys.

usage: lora_self.py ID6 [--epochs 2] [--micro 4096] [--step 8192]
Split: per capability, prompt ids sorted, index % 3 == 2 held out (20), rest train (40). Same for every source.
Variant 'flat' from FwdGain/fwd.py (prompt in chat template, target = reasoning + "\n\n" + content), cut to 384 tokens.
LoRA rank 16, alpha 32 on every nn.Linear inside the top half of the decoder blocks (MoE routers excluded;
gpt-oss experts are fused 3-D tensors, not nn.Linear, so gpt-oss gets attention only). AdamW lr 1e-4, wd 0.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/team06/wg/agents/FwdGain")
import fwd  # noqa: E402

fwd.MAXT = 384
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = "/home/team06/wg/results/LoraSelf"
CAPS = ("reasoning", "math", "IF", "agentic")


def load_rows():
    rows = [json.loads(l) for l in open(f"{ROOT}/data/corpus_raw.jsonl")]
    rows = [dict(r, src=r["source"]) for r in rows if r["kind"] == "teacher"]
    rows += [dict(r, src=r["model"]) for r in map(json.loads, open(f"{ROOT}/data/corpus_extra_other.jsonl"))]
    held = set()
    for c in CAPS:
        pids = sorted({r["prompt_id"] for r in rows if r["cap"] == c})
        assert len(pids) == 60, (c, len(pids))
        held |= {p for i, p in enumerate(pids) if i % 3 == 2}
    for r in rows:
        r["held"] = r["prompt_id"] in held
    return rows


class LoRA:
    def __init__(self, model, r, alpha, dev, attn_only=False):
        layers = max((m for n, m in model.named_modules() if n.endswith("layers") and isinstance(m, torch.nn.ModuleList)), key=len)
        top = list(layers)[len(layers) // 2:]
        self.mods, self.params, self.names = [], [], []
        for li, blk in enumerate(top):
            for n, m in blk.named_modules():
                if isinstance(m, torch.nn.Linear) and "router" not in n and not n.endswith("mlp.gate") and (not attn_only or "attn" in n):
                    d = m.weight.device
                    A = torch.zeros(r, m.in_features, device=d, dtype=torch.float32, requires_grad=True)
                    B = torch.zeros(m.out_features, r, device=d, dtype=torch.float32, requires_grad=True)
                    self.mods.append((m, A, B))
                    self.params += [A, B]
                    self.names.append(n)
        self.scale = alpha / r
        for m, A, B in self.mods:
            m.register_forward_hook(self._hook(A, B))
        print(f"LoRA on {len(self.mods)} linears in {len(top)} of {len(layers)} blocks; kinds={sorted(set(n.split('.')[-1] for n in self.names))} "
              f"params={sum(p.numel() for p in self.params) / 1e6:.1f}M", flush=True)

    def _hook(self, A, B):
        s = self.scale

        def h(mod, inp, out):
            x = inp[0]
            return out + s * F.linear(F.linear(x, A.to(x.dtype)), B.to(x.dtype))
        return h

    def reset(self, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            for m, A, B in self.mods:
                bound = 1 / math.sqrt(m.in_features)  # kaiming_uniform(a=sqrt(5)) as in peft
                A.copy_((torch.rand(A.shape, generator=g) * 2 - 1) * bound)
                B.zero_()


def batches(its, budget, rng=None):
    """Length-sorted buckets of at most `budget` padded tokens; shuffled order if rng given."""
    order = sorted(range(len(its)), key=lambda k: -len(its[k]["ids"]))
    out, cur = [], []
    for k in order:
        if cur and (len(cur) + 1) * len(its[cur[0]]["ids"]) > budget:
            out.append(cur)
            cur = []
        cur.append(k)
    out.append(cur)
    if rng is not None:
        rng.shuffle(out)
    return out


def token_lp(model, its, b, dev, pad):
    """Per-target-token log-probs (concatenated over the batch) with grad if enabled."""
    T = max(len(its[k]["ids"]) for k in b)
    x = torch.full((len(b), T), pad, dtype=torch.long)
    m = torch.zeros((len(b), T), dtype=torch.long)
    for j, k in enumerate(b):
        ids = its[k]["ids"]
        x[j, : len(ids)] = torch.tensor(ids)
        m[j, : len(ids)] = 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=x.to(dev), attention_mask=m.to(dev), use_cache=False).logits
    rows = torch.cat([torch.full((len(its[k]["ids"]) - its[k]["n_pre"],), j) for j, k in enumerate(b)]).to(logits.device)
    cols = torch.cat([torch.arange(its[k]["n_pre"] - 1, len(its[k]["ids"]) - 1) for k in b]).to(logits.device)
    tgt = torch.cat([torch.tensor(its[k]["ids"][its[k]["n_pre"]:]) for k in b]).to(logits.device)
    out = []
    for s in range(0, len(tgt), 2048):
        z = logits[rows[s:s + 2048], cols[s:s + 2048]].float().log_softmax(-1)
        out.append(z.gather(1, tgt[s:s + 2048, None])[:, 0])
    return torch.cat(out)


@torch.no_grad()
def evaluate(model, its, dev, pad, budget):
    model.eval()
    acc, per = {c: [0.0, 0] for c in CAPS}, {}
    for b in batches(its, budget):
        lp = token_lp(model, its, b, dev, pad).cpu()
        o = 0
        for k in b:
            n = len(its[k]["ids"]) - its[k]["n_pre"]
            a = acc[its[k]["cap"]]
            a[0] += lp[o:o + n].sum().item()
            a[1] += n
            per[its[k]["text_id"]] = (lp[o:o + n].sum().item(), n)
            o += n
    return {**{c: (a[0] / a[1] if a[1] else None, a[1]) for c, a in acc.items()}, "_t": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--micro", type=int, default=4096, help="padded tokens per forward")
    ap.add_argument("--step", type=int, default=8192, help="padded tokens per optimizer step")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--sources")
    ap.add_argument("--gc", action="store_true", help="gradient checkpointing (train mode while stepping)")
    ap.add_argument("--path", help="local snapshot dir of an unrelated reference model (output refgain_<model>[_attn].json)")
    ap.add_argument("--attn", action="store_true", help="LoRA on attention linears only (names containing 'attn')")
    ap.add_argument("--arch-from", help="container architecture/tokenizer for weights-only snapshots (L70: llama31_70b); every tensor is overwritten from the student")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t00 = time.time()
    rows = load_rows()
    if a.path:
        fwd.locate = lambda m: a.path
    tok = fwd.AutoTokenizer.from_pretrained(fwd.locate(a.arch_from or a.model))
    try:
        fam = fwd.family(tok)
    except RuntimeError:
        fam = "other"  # reference models: plain chat template, only the flat variant is used
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    data = {}
    for r in rows:
        p = fwd.pieces(tok, fam, r).get("flat")
        if p is None:
            continue
        e = fwd.encode(tok, p)
        if e["n_a"] + e["n_b"] == 0:
            continue
        data.setdefault(r["src"], {"train": [], "held": []})["held" if r["held"] else "train"].append(dict(ids=e["ids"], n_pre=e["n_pre"], cap=r["cap"], text_id=r["text_id"]))
    srcs = sorted(data, key=lambda s: (s.startswith("o_"), s))
    if a.sources:
        srcs = [s for s in srcs if s in a.sources.split(",")]
    for s in srcs:
        d = data[s]
        print(f"{s}: train {len(d['train'])} texts {sum(len(i['ids']) - i['n_pre'] for i in d['train'])} target tok; "
              f"held {len(d['held'])} texts {sum(len(i['ids']) - i['n_pre'] for i in d['held'])} target tok", flush=True)
    model = fwd.load_model(a.model, a.arch_from, list(range(torch.cuda.device_count())))
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    dev = model.get_input_embeddings().weight.device
    if a.gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoRA(model, a.rank, a.alpha, dev, a.attn)
    print(f"{a.model} family={fam} loaded {time.time() - t00:.0f}s", flush=True)
    name = ("refgain_" if a.path else "gain_") + a.model + ("_attn" if a.attn else "")
    path = f"{OUT}/{name}.json"
    part = f"{OUT}/partial_{name}.json"  # per-source progress; the final file appears only when all sources are done
    res = dict(model=a.model, family=fam, config=vars(a), lora_targets=sorted(set(lora.names)), sources={}, seconds={})
    for s in srcs:
        t0 = time.time()
        lora.reset(1234)
        opt = torch.optim.AdamW(lora.params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.999))
        tr, he = data[s]["train"], data[s]["held"]
        ev = [evaluate(model, he, dev, pad, 4 * a.micro)]
        lpe = None
        rng = random.Random(0)
        losses = []
        for ep in range(a.epochs):
            mbs = batches(tr, a.micro, rng)
            # group micro-batches into optimizer steps of about a.step padded tokens
            steps, cur, curt = [], [], 0
            for b in mbs:
                tt = len(b) * max(len(tr[k]["ids"]) for k in b)
                if cur and curt + tt > a.step:
                    steps.append(cur)
                    cur, curt = [], 0
                cur.append(b)
                curt += tt
            steps.append(cur)
            k_early = max(2, round(0.1 * len(steps)))  # early re-learning point: about 10% of epoch-1 steps, at least 2
            for si, st in enumerate(steps):
                model.train(a.gc)
                ntok = sum(len(tr[k]["ids"]) - tr[k]["n_pre"] for b in st for k in b)
                tot = 0.0
                for b in st:
                    lp = token_lp(model, tr, b, dev, pad)
                    loss = -lp.sum() / ntok
                    loss.backward()
                    tot += loss.item()
                opt.step()
                opt.zero_grad(set_to_none=True)
                losses.append(tot)
                if ep == 0 and si + 1 == k_early:
                    lpe = evaluate(model, he, dev, pad, 4 * a.micro)
                    res.setdefault("lpe_steps", {})[s] = k_early
            ev.append(evaluate(model, he, dev, pad, 4 * a.micro))
            print(f"{s} epoch {ep + 1}: steps={len(steps)} train_loss_last={losses[-1]:.3f} "
                  + " ".join(f"{c}={ev[-1][c][0] - ev[0][c][0]:+.3f}" for c in CAPS) + f" {time.time() - t0:.0f}s", flush=True)
        res["sources"][s] = {c: dict(**{f"lp{i}": round(e[c][0], 5) for i, e in enumerate(ev)}, lpe=round(lpe[c][0], 5), n_tokens=ev[0][c][1]) for c in CAPS}
        pt = res.setdefault("per_text", {})
        for tid, (s0, n0) in ev[0]["_t"].items():  # text_id -> [lp0, lpe, lp1, lp2, n_tokens] (sums over target tokens)
            pt[tid] = [round(s0, 4), round(lpe["_t"][tid][0], 4)] + [round(e["_t"][tid][0], 4) for e in ev[1:]] + [n0]
        if a.path:  # reference models only: held-out log-prob of every source under the final LoRA-s (transfer matrix)
            cr = res.setdefault("cross", {}).setdefault(s, {})
            for s2 in srcs:
                e2 = ev[-1] if s2 == s else evaluate(model, data[s2]["held"], dev, pad, 4 * a.micro)
                cr[s2] = {c: round(e2[c][0], 5) for c in CAPS}
        res.setdefault("train_loss", {})[s] = [round(x, 4) for x in losses]
        res["seconds"][s] = round(time.time() - t0, 1)
        res["seconds_total"] = round(time.time() - t00, 1)
        json.dump(res, open(part + ".tmp", "w"), indent=1)
        os.replace(part + ".tmp", part)
        print(f"SRC_DONE {s} {time.time() - t0:.0f}s", flush=True)
    os.replace(part, path)
    print(f"GAIN_DONE {a.model} {time.time() - t00:.0f}s", flush=True)


if __name__ == "__main__":
    main()
