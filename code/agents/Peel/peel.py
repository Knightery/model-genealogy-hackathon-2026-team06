"""Peel pilot: remove the last fine-tuning stage of ONE student S in weight space and sample the peeled model.

usage: peel.py ID6 [--teacher maverick] [--phases A,B] [--gc]
Uses only S's weights and teacher / outside-model texts (LoraSelf data splits).
1. Direction: LoRA (rank 16, alpha 32, every nn.Linear in ALL decoder blocks) on S with the teacher's train texts
   (all 4 capabilities), AdamW lr 1e-4, 2 epochs, lora_self.py batching. Adapter kept.
2. Variant A: S(-a) = S - a * (adapter update), implemented exactly by the LoRA hook with scale = -a * alpha/r;
   sample the 240 prompts (IsoProbe sample.py jobs/generate, seed 1, max_new 256) for a in 1,2,4,8 and 0.
3. Variant B: fresh LoRA, gradient ASCENT on the teacher's train texts + KL(S || S+adapter) on outside-model
   train texts (weight 1); checkpoints when the teacher's held-out NLL has risen by 0.2/0.5/1.0 nats/token; sample each.
Held-out log-probs of all 8 teachers + outside models are recorded at every level.
"""
import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, "/home/team06/wg/agents/LoraSelf")
sys.path.insert(0, "/home/team06/wg/agents/IsoProbe")
sys.path.insert(1, "/home/team06/wg/agents/FuncGrad")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import lora_self as LS  # noqa: E402  (imports FwdGain/fwd.py)
from sample import generate, jobs_for, readj, save, DATA  # noqa: E402

fwd = LS.fwd
fwd.MAXT = 384
OUT = "/home/team06/wg/results/Peel"
CAPS = LS.CAPS
T00 = time.time()


def log(*a):
    print(f"[{time.time() - T00:6.0f}s]", *a, flush=True)


class PeelLoRA:
    """lora_self.LoRA on every block, with a mutable scale (0 = adapter off)."""

    def __init__(self, model, r, alpha):
        layers = max((m for n, m in model.named_modules() if n.endswith("layers") and isinstance(m, torch.nn.ModuleList)), key=len)
        self.mods, self.params, self.names = [], [], []
        for li, blk in enumerate(layers):
            for n, m in blk.named_modules():
                if isinstance(m, torch.nn.Linear) and "router" not in n and not n.endswith("mlp.gate"):
                    d = m.weight.device
                    A = torch.zeros(r, m.in_features, device=d, dtype=torch.float32, requires_grad=True)
                    B = torch.zeros(m.out_features, r, device=d, dtype=torch.float32, requires_grad=True)
                    self.mods.append((m, A, B))
                    self.params += [A, B]
                    self.names.append(f"{li}.{n}")
        self.r, self.alpha = r, alpha
        self.trained = alpha / r
        self.scale = self.trained
        for m, A, B in self.mods:
            m.register_forward_hook(self._hook(A, B))
        log(f"LoRA on {len(self.mods)} linears in {len(layers)} blocks; params={sum(p.numel() for p in self.params) / 1e6:.1f}M")

    def _hook(self, A, B):
        def h(mod, inp, out):
            if self.scale == 0:
                return out
            x = inp[0]
            return out + self.scale * F.linear(F.linear(x, A.to(x.dtype)), B.to(x.dtype))
        return h

    def reset(self, seed):
        LS.LoRA.reset(self, seed)

    def state(self):
        return {"names": self.names, "r": self.r, "alpha": self.alpha,
                "A": [A.detach().cpu().clone() for _, A, _ in self.mods], "B": [B.detach().cpu().clone() for _, _, B in self.mods]}

    def load(self, st):
        with torch.no_grad():
            for (m, A, B), a, b in zip(self.mods, st["A"], st["B"], strict=True):
                A.copy_(a)
                B.copy_(b)


def held_all(model, data, dev, pad, srcs):
    """mean per-token log-prob of each source's held-out texts, per capability and overall."""
    out = {}
    for s in srcs:
        e = LS.evaluate(model, data[s]["held"], dev, pad, 16384)
        tot = sum(e[c][0] * e[c][1] for c in CAPS if e[c][0] is not None)
        n = sum(e[c][1] for c in CAPS if e[c][0] is not None)
        out[s] = {**{c: round(e[c][0], 5) for c in CAPS if e[c][0] is not None}, "all": round(tot / n, 5)}
    return out


def steps_of(tr, micro, step, rng):
    mbs = LS.batches(tr, micro, rng)
    steps, cur, curt = [], [], 0
    for b in mbs:
        tt = len(b) * max(len(tr[k]["ids"]) for k in b)
        if cur and curt + tt > step:
            steps.append(cur)
            cur, curt = [], 0
        cur.append(b)
        curt += tt
    steps.append(cur)
    return steps


def kl_retain(model, its, b, dev, pad, lora):
    """mean over target tokens of KL(p_S || p_{S+adapter}); reference pass with the adapter off."""
    T = max(len(its[k]["ids"]) for k in b)
    x = torch.full((len(b), T), pad, dtype=torch.long)
    m = torch.zeros((len(b), T), dtype=torch.long)
    for j, k in enumerate(b):
        ids = its[k]["ids"]
        x[j, : len(ids)] = torch.tensor(ids)
        m[j, : len(ids)] = 1
    x, m = x.to(dev), m.to(dev)
    rows = torch.cat([torch.full((len(its[k]["ids"]) - its[k]["n_pre"],), j) for j, k in enumerate(b)]).to(dev)
    cols = torch.cat([torch.arange(its[k]["n_pre"] - 1, len(its[k]["ids"]) - 1) for k in b]).to(dev)
    s0 = lora.scale
    lora.scale = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref = model(input_ids=x, attention_mask=m, use_cache=False).logits[rows, cols]
    lora.scale = s0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        cur = model(input_ids=x, attention_mask=m, use_cache=False).logits[rows, cols]
    tot = 0.0
    for s in range(0, len(rows), 1024):
        lr_ = ref[s:s + 1024].float().log_softmax(-1)
        lc = cur[s:s + 1024].float().log_softmax(-1)
        tot = tot + (lr_.exp() * (lr_ - lc)).sum()
    return tot / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--teacher", default="maverick")
    ap.add_argument("--phases", default="A,B")
    ap.add_argument("--gc", action="store_true")
    ap.add_argument("--micro", type=int, default=4096)
    ap.add_argument("--step", type=int, default=8192)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--b-lr", type=float, default=2e-5)
    ap.add_argument("--b-max-steps", type=int, default=400)
    ap.add_argument("--levels", default="1,2,4,8,0", help="variant A negation multipliers a")
    a = ap.parse_args()
    os.makedirs(f"{OUT}/adapters", exist_ok=True)
    id6, v = a.model, a.teacher
    runp = f"{OUT}/run_{id6}.json"
    run = readj(__import__("pathlib").Path(runp)) if os.path.exists(runp) else dict(model=id6, teacher=v, seconds={}, held={}, samples={})
    run["config"] = vars(a)

    def dump():
        json.dump(run, open(runp + ".tmp", "w"), indent=1)
        os.replace(runp + ".tmp", runp)

    rows = LS.load_rows()
    tok = fwd.AutoTokenizer.from_pretrained(fwd.locate(id6))
    fam = fwd.family(tok)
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
    others = [s for s in srcs if s.startswith("o_")]
    t = time.time()
    model = fwd.load_model(id6, None, [0])
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    dev = model.get_input_embeddings().weight.device
    if a.gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = PeelLoRA(model, 16, 32)
    run["seconds"]["load"] = round(time.time() - t, 1)
    log(f"{id6} fam={fam} loaded")

    tok.padding_side = "left"
    prompts = readj(DATA / "prompts/all.json")
    full_jobs, _ = jobs_for(tok, "s1", prompts)
    state = {"cut": False}

    def sample(tag):
        jobs = full_jobs
        if state["cut"]:
            keep = {c: sorted({j[1]["id"] for j in full_jobs if j[1]["cap"] == c})[:30] for c in CAPS}
            jobs = [j for j in full_jobs if j[1]["id"] in keep[j[1]["cap"]]]
        model.eval()
        model.config.use_cache = True
        t = time.time()
        out, bat = generate(model, tok, "G12", "s1", jobs, a.max_new, 1, 1024)
        model.config.use_cache = False
        dt = time.time() - t
        save(__import__("pathlib").Path(f"{OUT}/samples_{id6}_{tag}.json"), out)
        run["samples"][tag] = dict(rows=len(out), seconds=round(dt, 1), batches=bat, scale=lora.scale)
        if dt > 240 and not state["cut"]:
            state["cut"] = True
            run["cut_to_120_after"] = tag
        dump()
        log(f"SAMPLED {id6} {tag} rows={len(out)} {dt:.0f}s")

    if "A" in a.phases:
        adp = f"{OUT}/adapters/{id6}_{v}.pt"
        tr, he = data[v]["train"], data[v]["held"]
        if os.path.exists(adp):
            lora.load(torch.load(adp))
            log("loaded existing adapter")
        else:
            t = time.time()
            lora.reset(1234)
            lora.scale = 0
            run["held"]["A0"] = held_all(model, data, dev, pad, srcs)
            lora.scale = lora.trained
            opt = torch.optim.AdamW(lora.params, lr=1e-4, weight_decay=0.0)
            rng = random.Random(0)
            losses = []
            for ep in range(2):
                for st in steps_of(tr, a.micro, a.step, rng):
                    model.train(a.gc)
                    ntok = sum(len(tr[k]["ids"]) - tr[k]["n_pre"] for b in st for k in b)
                    tot = 0.0
                    for b in st:
                        loss = -LS.token_lp(model, tr, b, dev, pad).sum() / ntok
                        loss.backward()
                        tot += loss.item()
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    losses.append(round(tot, 4))
                log(f"direction epoch {ep + 1} loss {losses[-1]}")
            run["direction_train_loss"] = losses
            torch.save(lora.state(), adp)
            run["seconds"]["direction_train"] = round(time.time() - t, 1)
            run["held"]["A-1"] = held_all(model, data, dev, pad, srcs)  # S + adapter (scale +1)
            log(f"direction held {v}: {run['held']['A0'][v]['all']} -> {run['held']['A-1'][v]['all']}")
            dump()
        for al in [float(x) for x in a.levels.split(",")]:
            al = int(al) if al == int(al) else al
            lora.scale = -al * lora.trained
            t = time.time()
            run["held"][f"A{al}"] = held_all(model, data, dev, pad, srcs)
            log(f"A{al} held {v}: {run['held'][f'A{al}'][v]['all']} ({time.time() - t:.0f}s)")
            sample(f"A{al}")

    if "B" in a.phases:
        t = time.time()
        lora.reset(4321)
        lora.scale = lora.trained
        base = run["held"].get("A0") or None
        if base is None:
            lora.scale = 0
            base = run["held"]["A0"] = held_all(model, data, dev, pad, srcs)
            lora.scale = lora.trained
        nll0 = -base[v]["all"]
        tr = data[v]["train"]
        ret = [i for s in others for i in data[s]["train"]]
        opt = torch.optim.AdamW(lora.params, lr=a.b_lr, weight_decay=0.0)
        rng = random.Random(1)
        fb, rb = [], []
        levels = [0.2, 0.5, 1.0]
        trace = []
        micro = 2048
        for step in range(a.b_max_steps):
            if not fb:
                fb = LS.batches(tr, micro, rng)
            if not rb:
                rb = LS.batches(ret, micro, rng)
            b1, b2 = fb.pop(), rb.pop()
            model.train(a.gc)
            lp = LS.token_lp(model, tr, b1, dev, pad)
            forget = lp.mean()  # minimising the teacher's log-prob = gradient ascent on its NLL
            forget.backward()
            kl = kl_retain(model, ret, b2, dev, pad, lora)
            kl.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            rec = dict(step=step + 1, train_nll=round(-forget.item(), 4), kl=round(kl.item(), 5))
            if (step + 1) % 2 == 0:
                e = LS.evaluate(model, data[v]["held"], dev, pad, 16384)
                n = sum(e[c][1] for c in CAPS)
                rise = -sum(e[c][0] * e[c][1] for c in CAPS) / n - nll0
                rec["held_rise"] = round(rise, 4)
                while levels and rise >= levels[0]:
                    lv = levels.pop(0)
                    tag = f"B{lv}"
                    torch.save(lora.state(), f"{OUT}/adapters/{id6}_{tag}.pt")
                    run["held"][tag] = held_all(model, data, dev, pad, srcs)
                    run.setdefault("B_levels", {})[tag] = dict(step=step + 1, rise=round(rise, 4), seconds=round(time.time() - t, 1))
                    log(f"{tag} reached at step {step + 1} rise={rise:.3f} kl={kl.item():.4f}")
                    sample(tag)
            trace.append(rec)
            run["B_trace"] = trace
            if step % 10 == 0:
                log(rec)
                dump()
            if not levels:
                break
        run["seconds"]["B_total"] = round(time.time() - t, 1)
        dump()
    log(f"PEEL_DONE {id6}")


if __name__ == "__main__":
    main()
