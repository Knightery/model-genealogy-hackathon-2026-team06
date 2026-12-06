"""Dose from weights with a capability-aware clock (Main, 12:35 PM PT).
Statistic: mean-square change per element of 2-D weights in the lower half of the layers (diffusion-dominated:
same-text runs have cosine ~0.01 there), i.e. a count of optimizer steps. Tokens = statistic / rate, where the
rate is learned from OTHER labelled stages of the same kind (leave one stage out).
Kinds: 'mix_base' = four-capability mixture trained from the released base (G31 x3, G12 hubs x2);
       'chain'    = the A9 mixture chain, measured cumulatively from its base (own rate: different learning rate);
       'single'   = one stream added on top of a trained parent (G12 x8, L70 x2, O21 x1);
       'single_base' = one stream trained directly on the released base (L70 x1, O21 x1), scored with the 'single' rate.
Labels: public-key rows are exact; the others are inferred and reproduce the official private score."""
import json, os, sys, numpy as np, re
P = os.path.expanduser("~/studies/weight-genealogy-20261205"); sys.path.insert(0, P + "/lib"); import wg
R = json.load(open(P + "/results/Main/stage_clock.json")); pub = {m[:6] for m in wg.keys()}
CLASSES = [50, 100, 250]
cls = lambda x: CLASSES[int(np.argmin([abs(np.log(x / c)) for c in CLASSES]))]
rows = []
for r in R:
    if not r["tokens"]: continue
    caps = {s[1] for s in r["streams"]}
    if r["family"] == "A9": kind = "chain"
    elif r["n_streams"] == 4: kind = "mix_base"
    elif caps == {"agentic"}: kind = "single_agentic"
    else: kind = "single" if r["run"] == "addon" else "single_base"
    rows.append(dict(r, kind=kind, public=r["child"] in pub))
# A9: cumulative mean-square distance from the base needs the Gram; recompute from the root Gram
z = np.load(P + "/results/Trees/gram_A9_root.npz", allow_pickle=True); names = [str(n) for n in z["names"]]; order = [str(o)[:6] for o in z["order"]]
lay = np.array([int(m.group(1)) if (m := re.search(r"layers\.(\d+)\.", n)) else -1 for n in names]); L = lay.max() + 1
two = np.array([bool(re.search(r"(proj|mlp|fc|gate|up|down)", n)) and "norm" not in n and "embed" not in n and "lm_head" not in n for n in names])
sel = two & (lay >= 0) & (lay < L // 2); G = z["G"].astype(float); ne = z["numel"].astype(float)
b = order.index("de732c")
for r in rows:
    if r["kind"] == "chain":
        c = order.index(r["child"]); r["ms_lower"] = float((G[sel, c, c] + G[sel, b, b] - 2 * G[sel, c, b]).sum() / ne[sel].sum() * 1e10)
        r["per_stream"] = {"9bce30": 50, "7bfc48": 100, "627607": 250}[r["child"]]; r["tokens"] = 4 * r["per_stream"]
out = []; groups = {"mix_base": ["mix_base"], "chain": ["chain"], "single": ["single"], "single_base": ["single"]}
for r in rows:
    if r["kind"] not in groups: out.append(dict(r, pred=None)); continue
    ref = [x for x in rows if x["kind"] in groups[r["kind"]] and x is not r]
    rate = float(np.exp(np.mean([np.log(x["ms_lower"] / x["tokens"]) for x in ref])))
    pred = r["ms_lower"] / rate / r["n_streams"]; out.append(dict(r, pred=pred, rate=rate, n_ref=len(ref)))
print(f"{'fam':4s}{'stage':15s}{'kind':12s}{'label':>7s}{'pred':>8s}{'class':>6s}  ok  public")
ok = tot = 0; errs = []; okp = totp = 0
for r in out:
    if r["pred"] is None: print(f"{r['family']:4s}{r['stage']:15s}{r['kind']:12s}{r['per_stream']:7.1f}{'':>8s}{'':>6s}  untestable (only labelled stage of its kind)"); continue
    c = cls(r["pred"]); good = c == cls(r["per_stream"]); ok += good; tot += 1; errs.append(abs(r["pred"] / r["per_stream"] - 1))
    okp += good and r["public"]; totp += r["public"]
    print(f"{r['family']:4s}{r['stage']:15s}{r['kind']:12s}{r['per_stream']:7.1f}{r['pred']:8.1f}{c:6d}  {'Y' if good else 'N'}   {'public key' if r['public'] else 'inferred'}")
print(f"\ndose class correct: {ok} of {tot} ({ok/tot:.0%}); public-key rows {okp} of {totp}; inferred rows {ok-okp} of {tot-totp}")
print(f"median relative error of the token estimate: {np.median(errs):.1%}; 90th percentile {np.percentile(errs, 90):.1%}")
# null: shuffle labels within the testable set
rng = np.random.default_rng(0); t = [r for r in out if r["pred"] is not None]; lab = [cls(r["per_stream"]) for r in t]; pr = [cls(r["pred"]) for r in t]
null = [np.mean(np.array(pr) == rng.permutation(lab)) for _ in range(5000)]; print(f"shuffled-label accuracy: mean {np.mean(null):.2f}, 99th percentile {np.percentile(null, 99):.2f}")
# sensitivity: one pooled rate for everything except the A9 chain
t2 = [r for r in rows if r["kind"] != "chain" and r["kind"] != "single_agentic"]
okp2 = 0
for r in t2:
    rate = float(np.exp(np.mean([np.log(x["ms_lower"] / x["tokens"]) for x in t2 if x is not r]))); okp2 += cls(r["ms_lower"] / rate / r["n_streams"]) == cls(r["per_stream"])
print(f"sensitivity, one pooled rate for all non-A9 stages (no kinds): {okp2} of {len(t2)}")
json.dump([{k: v for k, v in r.items() if k not in ("streams",)} for r in out], open(P + "/results/Main/dose_clock_eval.json", "w"), indent=0, default=float)
# predictions for unlisted tool-call stages with the 'single' rate (CoT text) and with the agentic rate from the one listed agentic stage
single_rate = float(np.exp(np.mean([np.log(x["ms_lower"] / x["tokens"]) for x in rows if x["kind"] == "single"])))
ag = [x for x in rows if x["kind"] == "single_agentic"][0]; ag_rate = ag["ms_lower"] / ag["tokens"]
print(f"\nrates (mean-square x1e10 per M tokens): single CoT stream {single_rate:.3f}; listed tool-call stream (gpt-oss, n=1) {ag_rate:.3f}; ratio {ag_rate/single_rate:.1f}")
print("unlisted tool-call stages, predicted M tokens (with the tool-call rate | with the CoT rate):")
for r in R:
    if not r["tokens"] and r["family"] != "A9": print(f"  {r['family']:4s}{r['stage']:15s} {r['ms_lower']/ag_rate:6.1f} | {r['ms_lower']/single_rate:6.1f}")
