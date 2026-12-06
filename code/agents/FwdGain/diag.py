"""Padding / precision check on CPU in float32: single vs padded batch, and vs the stored GPU bf16 batched values.
usage: diag.py MODEL [--arch-from X] [--n 6]"""
import argparse, gzip, json, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import fwd

ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--n", type=int, default=6); ap.add_argument("--maxlen", type=int, default=260)
a = ap.parse_args()
m = a.model; name = m if m in fwd.ALIAS else m[:6]
rows = [json.loads(l) for l in open(f"{fwd.ROOT}/data/corpus_raw.jsonl")]
rows = [r for r in rows if r["kind"] == "teacher"]
tok = AutoTokenizer.from_pretrained(fwd.locate(fwd.TOK_FROM.get(m) or m)); fam = fwd.family(tok)
its = []
for ri, r in enumerate(rows[::37]):
    for v, parts in fwd.pieces(tok, fam, r).items():
        e = fwd.encode(tok, parts)
        if 40 < len(e["ids"]) <= a.maxlen and e["n_a"] + e["n_b"] > 20:
            its.append(dict(text_id=r["text_id"], variant=v, **e))
its = sorted(its, key=lambda i: len(i["ids"]))[:: max(1, len(its) // a.n)][: a.n]
print("items", [(i["text_id"], i["variant"], len(i["ids"])) for i in its], flush=True)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(fwd.locate(m), dtype=torch.float32, device_map={"": "cpu"}, use_kernels=False).eval()
print(f"loaded float32 cpu {time.time() - t0:.0f}s", flush=True)
pad = tok.pad_token_id if tok.pad_token_id is not None else 0
single = [dict(i) for i in its]
for s in single:
    fwd.score(model, [s], "cpu", pad, 10 ** 9, "single")
batch = [dict(i) for i in its]
fwd.score(model, batch, "cpu", pad, 10 ** 9, "batch")
stored = {}
with gzip.open(f"{fwd.OUT}/lp_{name}.jsonl.gz", "rt") as f:
    for l in f:
        j = json.loads(l); stored[(j["text_id"], j["variant"])] = j["tok_lp"]
for s, b in zip(single, batch):
    g = stored[(s["text_id"], s["variant"])]
    d1 = [abs(x - y) for x, y in zip(s["lp"], b["lp"])]
    d2 = [abs(x - y) for x, y in zip(s["lp"], g)]
    n = len(d1)
    print(f"{s['text_id']} {s['variant']} n={n} | f32 single vs f32 padded batch: max {max(d1):.5f} mean {sum(d1) / n:.5f} | "
          f"f32 single vs stored GPU bf16 batched: max {max(d2):.4f} mean_abs {sum(d2) / n:.4f} mean_signed {(sum(g) - sum(s['lp'])) / n:+.4f} "
          f"(mean lp f32 {sum(s['lp']) / n:.4f})", flush=True)
