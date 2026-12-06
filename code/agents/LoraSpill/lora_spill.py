"""Spill table: train a LoRA on one (source[, capability]) of training texts on a public reference model and score
the HELD-OUT texts of all 13 sources x 4 capabilities before (lp0, once) and after (per adapter).

usage: lora_spill.py --path SNAPSHOT --name SHORT --shard K/N [--epochs 2]
Adapters in order: 8 teachers (all caps), 32 teacher|cap, 5 o_ sources (all caps); shard K of N takes index % N == K.
Training recipe, split and text variant identical to agents/LoraSelf/lora_self.py (imported from there).
Output /home/team06/wg/results/LoraSpill/part_<name>_<K>.json, atomically replaced after every adapter.
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, "/home/team06/wg/agents/LoraSelf")
import lora_self as L  # noqa: E402

fwd = L.fwd
CAPS = L.CAPS
OUT = "/home/team06/wg/results/LoraSpill"


def adapter_list(teachers, others):
    return list(teachers) + [f"{t}|{c}" for t in teachers for c in CAPS] + list(others)


@torch.no_grad()
def score_all(model, held, dev, pad, budget):
    """held: list of items with src, cap, n_chars. Returns {src: {cap: {lp, n_tokens, n_chars}}}."""
    model.eval()
    out = {}
    for b in L.batches(held, budget):
        lp = L.token_lp(model, held, b, dev, pad).cpu()
        o = 0
        for k in b:
            it = held[k]
            n = len(it["ids"]) - it["n_pre"]
            cell = out.setdefault(it["src"], {}).setdefault(it["cap"], dict(lp=0.0, n_tokens=0, n_chars=0))
            cell["lp"] += lp[o:o + n].sum().item()
            cell["n_tokens"] += n
            cell["n_chars"] += it["n_chars"]
            o += n
    for s in out.values():
        for c in s.values():
            c["lp"] = round(c["lp"], 4)
    return out


def train(model, lora, tr, dev, pad, a, seed=1234):
    lora.reset(seed)
    opt = torch.optim.AdamW(lora.params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.999))
    rng = random.Random(0)
    losses = []
    for ep in range(a.epochs):
        steps, cur, curt = [], [], 0
        for b in L.batches(tr, a.micro, rng):
            tt = len(b) * max(len(tr[k]["ids"]) for k in b)
            if cur and curt + tt > a.step:
                steps.append(cur)
                cur, curt = [], 0
            cur.append(b)
            curt += tt
        steps.append(cur)
        for st in steps:
            model.train(a.gc)
            ntok = sum(len(tr[k]["ids"]) - tr[k]["n_pre"] for b in st for k in b)
            tot = 0.0
            for b in st:
                loss = -L.token_lp(model, tr, b, dev, pad).sum() / ntok
                loss.backward()
                tot += loss.item()
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(round(tot, 4))
    return losses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only", help="comma list of adapter keys (overrides shard list)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--micro", type=int, default=4096)
    ap.add_argument("--step", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--gc", action="store_true")
    a = ap.parse_args()
    K, N = map(int, a.shard.split("/"))
    os.makedirs(OUT, exist_ok=True)
    t00 = time.time()
    rows = L.load_rows()
    fwd.locate = lambda m: a.path
    tok = fwd.AutoTokenizer.from_pretrained(a.path)
    try:
        fam = fwd.family(tok)
    except RuntimeError:
        fam = "other"
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    train_items, held = {}, []
    for r in rows:
        p = fwd.pieces(tok, fam, r).get("flat")
        if p is None:
            continue
        e = fwd.encode(tok, p)
        if e["n_a"] + e["n_b"] == 0:
            continue
        # characters covered by the kept target tokens (after the 384-token cut)
        text, c0 = "".join(p), len(p[0])
        offs = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        kept = offs[e["n_pre"]:len(e["ids"])]
        n_chars = (kept[-1][1] - max(c0, kept[0][0])) if kept else 0
        it = dict(ids=e["ids"], n_pre=e["n_pre"], cap=r["cap"], src=r["src"], n_chars=n_chars)
        if r["held"]:
            held.append(it)
        else:
            train_items.setdefault(r["src"], []).append(it)
    srcs = sorted(train_items, key=lambda s: (s.startswith("o_"), s))
    teachers = [s for s in srcs if not s.startswith("o_")]
    others = [s for s in srcs if s.startswith("o_")]
    full = adapter_list(teachers, others)
    mine = a.only.split(",") if a.only else [x for i, x in enumerate(full) if i % N == K]
    print(f"sources {srcs}; held {len(held)} texts {sum(len(i['ids']) - i['n_pre'] for i in held)} tok; "
          f"shard {K}/{N}: {len(mine)} adapters {mine}", flush=True)
    model = fwd.load_model(a.name, None, list(range(torch.cuda.device_count())))
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    dev = model.get_input_embeddings().weight.device
    if a.gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = L.LoRA(model, a.rank, a.alpha, dev)
    path = f"{OUT}/part_{a.name}_{K}.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    if res.get("config", {}).get("epochs") != a.epochs:
        res = {}
    res.update(model=a.name, path=a.path, family=fam, config=vars(a), lora_targets=sorted(set(lora.names)))
    res.setdefault("adapters", {}), res.setdefault("seconds", {}), res.setdefault("train_loss", {})

    def save():
        json.dump(res, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)

    if "lp0" not in res:
        t0 = time.time()
        res["lp0"] = score_all(model, held, dev, pad, 4 * a.micro)
        res["seconds"]["_lp0"] = round(time.time() - t0, 1)
        save()
    print(f"{a.name} loaded+lp0 {time.time() - t00:.0f}s", flush=True)
    for ad in mine:
        if ad in res["adapters"]:
            continue
        t0 = time.time()
        src, _, cap = ad.partition("|")
        tr = [i for i in train_items[src] if not cap or i["cap"] == cap]
        losses = train(model, lora, tr, dev, pad, a)
        res["adapters"][ad] = score_all(model, held, dev, pad, 4 * a.micro)
        res["train_loss"][ad] = losses
        res["seconds"][ad] = round(time.time() - t0, 1)
        save()
        g = res["adapters"][ad][src]
        own = sum(g[c]["lp"] - res["lp0"][src][c]["lp"] for c in g) / sum(g[c]["n_tokens"] for c in g)
        print(f"ADAPTER_DONE {ad} n_train={len(tr)} steps={len(losses)} loss {losses[0]:.3f}->{losses[-1]:.3f} "
              f"own_gain/tok={own:+.4f} {time.time() - t0:.0f}s", flush=True)
    print(f"SHARD_DONE {a.name} {K}/{N} {time.time() - t00:.0f}s", flush=True)


if __name__ == "__main__":
    main()
