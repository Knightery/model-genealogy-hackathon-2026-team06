"""Forward log-probabilities of corpus texts under one checkpoint, in the per-text contract format.

One gzip JSONL per checkpoint: {text_id, variant, n_prefix, n_a, lp_a, n_b, lp_b, tok_lp[, n_open, n_close]}.
Variants (prompt tokens are never counted; the target is cut to its first 512 tokens):
  c     prefix = own chat template on (system, user) + generation prompt, reasoning off; target = content
  flat  same prefix; target = (reasoning + "\n\n" + content).strip() as ordinary answer text
  rc    families with a reasoning channel only: prefix with reasoning on; target = reasoning in the
        native channel (span a, channel markup included, n_open/n_close markup tokens) + content (span b)
usage: fwd.py MODEL... --gpu 0 [--arch-from llama31_70b] [--kind teacher] [--budget 16000] [--dry]
MODEL = 6-hex prefix of a hackathon checkpoint, or gptoss20b / llama31_70b.
No answer keys, no gradients.
"""
import argparse
import gc
import glob
import gzip
import json
import os
import re
import time

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

HUB = "/var/cache/genealogy-hackathon/hub"
PUB = os.path.expanduser("~/wg/hf/pub")
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.expanduser("~/wg/results/FwdGain")
ALIAS = {"gptoss20b": "models--unsloth--gpt-oss-20b-BF16", "llama31_70b": "models--unsloth--Meta-Llama-3.1-70B-Instruct"}
TOK_FROM = {"gptoss20b": "9e85d3"}  # the public gpt-oss base ships no chat template
MAXT = 512
G31 = set("f1321c fc7a68 13b7fe f1a05b d3b383 379dbc 7713b7 bf24be".split())  # Gemma 31B: smaller batches (one 80 GB GPU)


def snap(m):
    return sorted(glob.glob(f"{HUB}/models--henryac--{m}*/snapshots/*"))[0]


def locate(m):
    return sorted(glob.glob(f"{PUB}/{ALIAS[m]}/snapshots/*"))[0] if m in ALIAS else snap(m)


def load_model(m, arch_from, gpus, shell=None):
    """Same as FuncGrad gen.py: shell = loaded model of the same architecture, overwritten in place."""
    reused = shell is not None
    if shell is None:
        dm = {"": f"cuda:{gpus[0]}"} if len(gpus) == 1 else "auto"
        kw = {} if len(gpus) == 1 else {"max_memory": {g: "68GiB" for g in gpus}}
        shell = AutoModelForCausalLM.from_pretrained(locate(arch_from or m), dtype=torch.bfloat16, device_map=dm, use_kernels=False, **kw)
    if arch_from and (m not in ALIAS or reused):  # a reused shell holds the previous checkpoint: overwrite for the base too
        sd, n = shell.state_dict(), 0
        for f in sorted(glob.glob(f"{locate(m)}/*.safetensors")):
            with safe_open(f, "pt") as sf:
                for k in sf.keys():
                    with torch.no_grad():
                        sd[k].copy_(sf.get_tensor(k))
                    n += 1
        print(f"overwrote {n} of {len(sd)} tensors from {m}", flush=True)
        assert n == len(sd), "tensor count mismatch"
    return shell.eval()


def family(tok):
    s = tok.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True, tokenize=False)
    if "<|turn>" in s:
        return "gemma"
    if "<|channel|>" in s or s.endswith("<|start|>assistant"):
        return "harmony"
    if "<|assistant_start|>" in s:
        return "apertus"
    if "<|start_header_id|>" in s:
        return "llama"
    raise RuntimeError(f"unknown template: {s[-80:]!r}")


def pieces(tok, fam, r):
    """variant -> (prefix, opener, reasoning, closer, answer); a = opener+reasoning+closer, b = answer."""
    msgs = ([{"role": "system", "content": r["system"]}] if r["system"] else []) + [{"role": "user", "content": r["user"]}]

    def tpl(think):
        s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=think)
        return re.sub(r"Current date: \d{4}-\d{2}-\d{2}", "Current date: 2026-12-05", s)  # harmony template prints today's date

    rs, cs = (r["reasoning"] or "").strip(), (r["content"] or "").strip()
    flat = ((r["reasoning"] or "") + "\n\n" + (r["content"] or "")).strip()
    off = tpl(False)
    if fam == "harmony":
        off += "<|channel|>final<|message|>"
    out = {}
    if cs:
        out["c"] = (off, "", "", "", cs)
    if flat:
        out["flat"] = (off, "", "", "", flat)
    if rs and fam != "llama":
        if fam == "gemma":
            op, cl = "<|channel>thought\n", "\n<channel|>"
        elif fam == "harmony":
            op, cl = "<|channel|>analysis<|message|>", "<|end|><|start|>assistant<|channel|>final<|message|>"
        else:
            op, cl = "<|inner_prefix|>", "<|inner_suffix|>"
        # a reasoning text with no answer was cut by the teacher's length limit: no closer
        out["rc"] = (tpl(True), op, rs, cl if cs else "", cs)
    return out


def encode(tok, parts):
    pre, op, rs, cl, cs = parts
    text = pre + op + rs + cl + cs
    c0, c1, c2, c3 = len(pre), len(pre + op), len(pre + op + rs), len(pre + op + rs + cl)
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, st = e["input_ids"], [o[0] for o in e["offset_mapping"]]
    n_pre = sum(s < c0 for s in st)
    straddle = int(n_pre > 0 and e["offset_mapping"][n_pre - 1][1] > c0)
    ids, st = ids[: n_pre + MAXT], st[: n_pre + MAXT]
    n_a = sum(c0 <= s < c3 for s in st)
    return dict(ids=ids, n_pre=n_pre, n_a=n_a, n_b=len(ids) - n_pre - n_a, straddle=straddle,
                n_open=sum(c0 <= s < c1 for s in st), n_close=sum(c2 <= s < c3 for s in st))


def show(tok, it):
    i, n, a = it["ids"], it["n_pre"], it["n_a"]
    d = lambda x: tok.decode(x, skip_special_tokens=False)
    s = (f"span {it['variant']:4} {it['text_id']}: n_prefix={n} n_a={a} n_b={it['n_b']} | prefix_end={d(i[max(0, n - 8):n])!r} "
         f"| target_start={d(i[n:n + 8])!r}")
    if a:
        s += f" | a_end={d(i[n + a - 6:n + a])!r} | b_start={d(i[n + a:n + a + 6])!r}"
    return s + f" | end={d(i[-5:])!r}"


@torch.no_grad()
def score(model, its, dev, pad, budget, tag):
    """Fills it['lp'] (list of per-target-token log-probs).  Batches of similar length, longest first."""
    order = sorted(range(len(its)), key=lambda k: -len(its[k]["ids"]))
    batches, cur = [], []
    for k in order:
        if cur and (len(cur) + 1) * len(its[cur[0]]["ids"]) > budget:
            batches.append(cur)
            cur = []
        cur.append(k)
    batches.append(cur)
    t0, done = time.time(), 0
    for bi, b in enumerate(batches):
        T = len(its[b[0]]["ids"])
        x = torch.full((len(b), T), pad, dtype=torch.long)
        m = torch.zeros((len(b), T), dtype=torch.long)
        for j, k in enumerate(b):
            ids = its[k]["ids"]
            x[j, : len(ids)] = torch.tensor(ids)
            m[j, : len(ids)] = 1
        logits = model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits
        V = logits.shape[-1]
        rows = torch.cat([torch.full((len(its[k]["ids"]) - its[k]["n_pre"],), j) for j, k in enumerate(b)])
        cols = torch.cat([torch.arange(its[k]["n_pre"] - 1, len(its[k]["ids"]) - 1) for k in b])
        tgt = torch.cat([torch.tensor(its[k]["ids"][its[k]["n_pre"]:]) for k in b])
        lp = torch.empty(len(tgt))
        for s in range(0, len(tgt), 2048):
            sl = slice(s, s + 2048)
            z = logits[rows[sl].to(logits.device), cols[sl].to(logits.device)].float().log_softmax(-1)
            t = tgt[sl].to(z.device)
            v = z.gather(1, t.clamp(max=V - 1)[:, None])[:, 0]
            lp[sl] = torch.where(t < V, v, torch.full_like(v, float("nan"))).cpu()
        del logits
        o = 0
        for k in b:
            n = len(its[k]["ids"]) - its[k]["n_pre"]
            its[k]["lp"] = lp[o : o + n].tolist()
            o += n
        done += len(b)
        if bi % 25 == 0:
            print(f"{tag} batch {bi}/{len(batches)} T={T} B={len(b)} done={done}/{len(its)} {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--arch-from")
    ap.add_argument("--kind", default="teacher", choices=["teacher", "student", "all"])
    ap.add_argument("--corpus", default="corpus_raw.jsonl", help="file under data/")
    ap.add_argument("--out", default="lp", help="output file prefix: <out>_<id6>.jsonl.gz")
    ap.add_argument("--budget", type=int, default=16000, help="padded tokens per batch; 0 = the budget used for the teacher rows of that family")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--dry", action="store_true", help="tokenize and print span checks only")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--claim", action="store_true", help="take a per-checkpoint lock so parallel workers can share a list")
    ap.add_argument("--spans", action="store_true", help="write spans_<id>.jsonl.gz (prefix string, target ids) and exit; no model load")
    a = ap.parse_args()
    gpus = [int(g) for g in a.gpu.split(",")]
    rows = [json.loads(l) for l in open(f"{ROOT}/data/{a.corpus}")]
    rows = [r for r in rows if a.kind == "all" or r["kind"] == a.kind]
    if a.limit:
        rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]
    os.makedirs(OUT, exist_ok=True)
    model = None
    for m in a.models:
        name = m if m in ALIAS else m[:6]
        path = f"{OUT}/{a.out}_{name}{a.tag}.jsonl.gz"
        if os.path.exists(path) and not a.redo and not a.dry and not a.spans:
            print(f"skip {name}: exists", flush=True)
            continue
        if a.claim:  # several workers share one ordered list: first to create the lock directory scores the checkpoint
            try:
                os.mkdir(f"{OUT}/.lock_{name}{a.tag}" if a.out == "lp" else f"{OUT}/.lock_{a.out}_{name}{a.tag}")
            except FileExistsError:
                print(f"skip {name}: claimed by another worker", flush=True)
                continue
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(locate(TOK_FROM.get(m) or a.arch_from or m))
        fam = family(tok)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        its = []
        for ri, r in enumerate(rows):
            for v, parts in pieces(tok, fam, r).items():
                e = encode(tok, parts)
                if e["n_a"] + e["n_b"] > 0:
                    its.append(dict(row=ri, text_id=r["text_id"], variant=v, **e))
        print(f"{name} family={fam} items={len(its)} " + " ".join(f"{v}={sum(i['variant'] == v for i in its)}" for v in ("c", "flat", "rc"))
              + f" tokens={sum(len(i['ids']) for i in its)} target_tokens={sum(i['n_a'] + i['n_b'] for i in its)}"
              + f" straddle={sum(i['straddle'] for i in its)} tokenize={time.time() - t0:.0f}s", flush=True)
        for v in ("c", "flat", "rc"):
            ex = [i for i in its if i["variant"] == v and i["n_b"] > 0 and i["n_pre"] + MAXT > len(i["ids"])]
            if ex:
                print(show(tok, ex[len(ex) // 2]), flush=True)
        if a.spans:  # tokenization sidecar for byte-level QC: rendered prefix string and target token ids per row
            with gzip.open(f"{OUT}/spans_{name}.jsonl.gz", "wt", compresslevel=4) as f:
                for i in its:
                    parts = pieces(tok, fam, rows[i["row"]])[i["variant"]]
                    f.write(json.dumps(dict(text_id=i["text_id"], variant=i["variant"], prefix=parts[0], n_prefix=i["n_pre"], n_a=i["n_a"], n_b=i["n_b"],
                                            n_open=i["n_open"], n_close=i["n_close"], straddle=i["straddle"], target_ids=i["ids"][i["n_pre"]:])) + "\n")
            print(f"SPANS_DONE {name}", flush=True)
        if a.dry or a.spans:
            continue
        model = load_model(m, a.arch_from, gpus, model if a.arch_from else None)
        dev = model.get_input_embeddings().weight.device
        t1 = time.time()
        print(f"{name} loaded {t1 - t0:.0f}s", flush=True)
        budget = a.budget or (4000 if name in G31 else {"harmony": 24000, "apertus": 24000, "llama": 10000}.get(fam, 16000))
        score(model, its, dev, pad, budget, name)
        # batching check: three texts scored alone must match their batched values
        chk = [its[k] for k in (len(its) // 5, len(its) // 2, 4 * len(its) // 5)]
        ref = [dict(c, lp=None) for c in chk]
        for c in ref:
            score(model, [c], dev, pad, budget, name + " check")
        diff = max(max(abs(x - y) for x, y in zip(c["lp"], d["lp"])) for c, d in zip(ref, chk))
        nan = sum(sum(x != x for x in i["lp"]) for i in its)
        tmp = path + ".tmp"
        with gzip.open(tmp, "wt", compresslevel=4) as f:
            for i in sorted(its, key=lambda i: (i["row"], i["variant"])):
                lp, na = i["lp"], i["n_a"]
                rec = dict(text_id=i["text_id"], variant=i["variant"], n_prefix=i["n_pre"], n_a=na, lp_a=round(sum(lp[:na]), 4),
                           n_b=i["n_b"], lp_b=round(sum(lp[na:]), 4), tok_lp=[round(x, 4) for x in lp])
                if i["variant"] == "rc":
                    rec.update(n_open=i["n_open"], n_close=i["n_close"])
                f.write(json.dumps(rec) + "\n")
        os.replace(tmp, path)
        # summary: mean per-token log-prob by source and variant
        agg = {}
        for i in its:
            src = rows[i["row"]]["source"]
            s = agg.setdefault(i["variant"], {}).setdefault(src, [0.0, 0])
            s[0] += sum(x for x in i["lp"] if x == x)
            s[1] += len(i["lp"])
        meta = dict(model=name, family=fam, corpus=a.corpus, budget=budget, rows=len(its), by_variant={v: sum(i["variant"] == v for i in its) for v in ("c", "flat", "rc")},
                    seconds=round(time.time() - t0, 1), score_seconds=round(time.time() - t1, 1), batch_check_max_abs_diff=diff, nan_tokens=nan,
                    target_tokens=sum(len(i["lp"]) for i in its),
                    mean_lp={v: {s: round(x[0] / x[1], 4) for s, x in d.items()} for v, d in agg.items()})
        json.dump(meta, open(f"{OUT}/{a.out}_{name}{a.tag}.meta.json", "w"), indent=1)
        print(f"LP_DONE {name} rows={len(its)} {time.time() - t0:.0f}s check_diff={diff:.4f} nan={nan} flat: "
              + " ".join(f"{s}={x:.3f}" for s, x in sorted(meta["mean_lp"]["flat"].items())), flush=True)
        if not a.arch_from:
            del model
            model = None
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
