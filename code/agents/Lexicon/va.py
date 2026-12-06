"""VocabAlgebra (specs/VocabAlgebra.md) for the two Gemma families G12 + G31 (one token-id space).
Intensity a_s(t) = log1p(#changed bf16 elements of row t in stage s); residual z_s = a_s - b_s*abar - c_s (abar = family
mean over its stages, LS fit over rows); signature S_u(k) = top-k rows of z_u; enrichment E(u->s) = mean percentile of
z_s over S_u(k); null = 200 random row sets matched on deciles of abar (of u's family).
Outputs results/Lexicon/{tokenizer_check.json, validation.csv, enrichment.csv, style_rows.csv, channel_rows.csv, va_stages.npz}"""
import csv, glob, json, sys, numpy as np
from scipy.stats import rankdata
import lexlib as L

H = "/var/cache/genealogy-hackathon/hub"
# ------------------------------------------------------------------ 0. tokenizer check
tj = {f: json.load(open(glob.glob(f"{H}/models--henryac--{r}/snapshots/*/tokenizer.json")[0]))
      for f, r in [("G12", "1332faafd21c4f19a6ed208fd74dd9dd"), ("G31", "f1321ca9de0140ae86ae18a27c821e39")]}
va_, vb_ = tj["G12"]["model"]["vocab"], tj["G31"]["model"]["vocab"]
inv = lambda v: {i: s for s, i in v.items()}
ia_, ib_ = inv(va_), inv(vb_)
mism = [i for i in set(ia_) | set(ib_) if ia_.get(i) != ib_.get(i)]
aa = {a["id"]: (a["content"], a.get("special")) for a in tj["G12"]["added_tokens"]}
ab = {a["id"]: (a["content"], a.get("special")) for a in tj["G31"]["added_tokens"]}
amism = [i for i in set(aa) | set(ab) if aa.get(i) != ab.get(i)]
tokcheck = dict(vocab_size=[len(va_), len(vb_)], vocab_id_mismatches=len(mism), mismatch_examples=[(i, ia_.get(i), ib_.get(i)) for i in sorted(mism)[:20]],
                added_tokens=[len(aa), len(ab)], added_mismatches=[(i, aa.get(i), ab.get(i)) for i in sorted(amism)[:20]],
                merges_identical=tj["G12"]["model"].get("merges") == tj["G31"]["model"].get("merges"),
                full_json_identical=tj["G12"] == tj["G31"])
json.dump(tokcheck, open(f"{L.R}/tokenizer_check.json", "w"), indent=1)
print("tokenizer check:", {k: v for k, v in tokcheck.items() if k != "mismatch_examples"})

# ------------------------------------------------------------------ 1. stages
G12 = {  # stage name -> edge
    "H1:ctl>c6777c": "1332fa>c6777c", "H2:ctl>7bb2db": "1332fa>7bb2db",
    "X1a:c6777c>5ba3ff": "c6777c>5ba3ff", "X1b:7bb2db>e1242b": "7bb2db>e1242b",
    "X2a:c6777c>81ae97": "c6777c>81ae97", "X2b:7bb2db>fa705e": "7bb2db>fa705e",
    "X3a:c6777c>a39835": "c6777c>a39835", "X3b:7bb2db>b38a45": "7bb2db>b38a45",
    "X4a:c6777c>378bfb": "c6777c>378bfb", "X4b:7bb2db>d0f25b": "7bb2db>d0f25b",
    "L:5ba3ff>c7d392": "5ba3ff>c7d392", "L:c7d392>536a63": "c7d392>536a63", "L:a39835>038c3e": "a39835>038c3e",
    "L:378bfb>9870ba": "378bfb>9870ba", "L:81ae97>9c7723": "81ae97>9c7723", "L:9c7723>7d6c36": "9c7723>7d6c36",
    "L:e1242b>db5bb7": "e1242b>db5bb7", "L:db5bb7>fcc75b": "db5bb7>fcc75b", "L:b38a45>c65c6a": "b38a45>c65c6a",
    "L:d0f25b>3ebcc2": "d0f25b>3ebcc2", "L:3ebcc2>5ca812": "3ebcc2>5ca812",
}
G12_FULLONLY = {  # first-step / second-step split through the non-challenge intermediates (FULL tier only; not stages)
    "F:c6777c>7a7632": "c6777c>7a7632", "F:7a7632>5ba3ff": "7a7632>5ba3ff", "F:7bb2db>b46506": "7bb2db>b46506", "F:b46506>e1242b": "b46506>e1242b",
    "F:c6777c>ab8c9a": "c6777c>ab8c9a", "F:ab8c9a>81ae97": "ab8c9a>81ae97", "F:7bb2db>cb47cd": "7bb2db>cb47cd", "F:cb47cd>fa705e": "cb47cd>fa705e",
    "F:c6777c>910f15": "c6777c>910f15", "F:910f15>a39835": "910f15>a39835", "F:7bb2db>1b0600": "7bb2db>1b0600", "F:1b0600>b38a45": "1b0600>b38a45",
    "F:c6777c>a94957": "c6777c>a94957", "F:a94957>378bfb": "a94957>378bfb", "F:7bb2db>9082a3": "7bb2db>9082a3", "F:9082a3>d0f25b": "9082a3>d0f25b",
}
G31 = {  # Trees: control->fc7a68 ; control->13b7fe->7713b7->bf24be ; control->f1a05b->d3b383->379dbc
    "G31:ctl>fc7a68": "f1321c>fc7a68", "G31:ctl>13b7fe": "f1321c>13b7fe", "G31:13b7fe>7713b7": "13b7fe>7713b7",
    "G31:7713b7>bf24be": "7713b7>bf24be", "G31:ctl>f1a05b": "f1321c>f1a05b", "G31:f1a05b>d3b383": "f1a05b>d3b383",
    "G31:d3b383>379dbc": "d3b383>379dbc", "G31:ctl>d3b383(cum)": "f1321c>d3b383",
}
exec(__import__("pathlib").Path(__file__).with_name("_private_va.py").read_text())  # private-split labels, published after the deadline
SHARED_CKPT = {frozenset(["H1:ctl>c6777c", "X4a:c6777c>378bfb"]), frozenset(["H2:ctl>7bb2db", "X4b:7bb2db>d0f25b"])}

V = 262144
toks, text, spec = L.vocab("G12")
live = ~spec[:V]
live[255999:] = False  # multimodal placeholder rows
idx = np.where(live)[0]


# Pre-declared variants (all reported in validation_variants.json):
#   V0 spec exact: a = log1p(#changed elements), covariate abar
#   V1 same a, covariates abar + log parent row norm (bit flips depend on element size vs ULP)
#   V2 a = log(row L2 of delta), covariates abar + log parent row norm (does not saturate on dense stages)
#   V3 a = log1p(ULP distance summed over the row), covariates abar + log parent row norm
VARIANT = sys.argv[1] if len(sys.argv) > 1 else "V0"
STAT = {"V0": 1, "V1": 1, "V2": 0, "V3": 3}[VARIANT]
SUF = "" if VARIANT == "V0" else f"_{VARIANT}"


def load_stages(fam, stages):
    fp = L.load_fp(fam)
    A, N = {}, {}
    for name, e in stages.items():
        a, b = e.split(">")
        k = e if e in fp.files else f"{b}>{a}"
        x = fp[k][STAT][:V].astype(np.float64)
        A[name] = np.log(x + 1e-6) if STAT == 0 else np.log1p(x)
        N[name] = np.log(fp[f"norm_{k.split('>')[0]}"][:V].astype(np.float64) + 1e-6)
    return A, N


(A12, N12), (A12f, N12f), (A31, N31) = load_stages("G12", G12), load_stages("G12", G12_FULLONLY), load_stages("G31", G31)
NORM = {**N12, **N12f, **N31}
fam_of = {**{n: "G12" for n in G12}, **{n: "G12" for n in G12_FULLONLY}, **{n: "G31" for n in G31}}
# family means over its stages (G31: the 7 true stages, not the cumulative)
abar = {"G12": np.mean([A12[n] for n in G12], 0),
        "G31": np.mean([A31[n] for n in G31 if "(cum)" not in n], 0)}
Z = {}
for n, a in {**A12, **A12f, **A31}.items():
    ab = abar[fam_of[n]]
    cov = [ab[idx], np.ones(len(idx))] + ([NORM[n][idx]] if VARIANT != "V0" else [])
    X = np.stack(cov, 1)
    coef, *_ = np.linalg.lstsq(X, a[idx], rcond=None)
    z = np.full(V, np.nan)
    z[idx] = a[idx] - X @ coef
    Z[n] = z
names = list(Z)
PCT = {n: np.full(V, np.nan) for n in names}
for n in names:
    PCT[n][idx] = (rankdata(Z[n][idx]) - 0.5) / len(idx)
np.savez_compressed(f"{L.R}/va_stages{SUF}.npz", names=np.array(names), idx=idx, **{f"z::{n}": Z[n][idx].astype(np.float32) for n in names})

rng = np.random.default_rng(0)
dec = {f: np.searchsorted(np.quantile(abar[f][idx], np.linspace(0, 1, 11)[1:-1]), abar[f][idx]) for f in abar}
dec_rows = {f: [np.where(dec[f] == d)[0] for d in range(10)] for f in abar}
KS = [200, 1000, 5000]
sig = {}
for n in names:
    o = np.argsort(-Z[n][idx])
    sig[n] = {k: o[:k] for k in KS}  # positions in idx


def enrich(u, s, k):
    S = sig[u][k]
    p = PCT[s][idx]
    E = float(p[S].mean())
    d = dec[fam_of[u]][S]
    counts = np.bincount(d, minlength=10)
    tot = np.zeros(200)
    for j in range(10):
        if counts[j]:
            rj = dec_rows[fam_of[u]][j]
            tot += p[rj[rng.integers(0, len(rj), size=(200, counts[j]))]].sum(1)
    nulls = tot / len(S)
    mu, sd = float(np.mean(nulls)), float(np.std(nulls))
    return E, mu, sd, (E - mu) / sd


# ------------------------------------------------------------------ 2. validation.csv
rows = []
R = list(REFS)
for u in R:
    for s in R:
        if u == s:
            continue
        share = len(REFS[u] & REFS[s])
        for k in KS:
            E, mu, sd, z = enrich(u, s, k)
            rows.append(dict(u=u, s=s, k=k, shares_streams=share, label=int(share > 0), shared_checkpoint=int(frozenset([u, s]) in SHARED_CKPT),
                             E=round(E, 4), null_mean=round(mu, 4), null_sd=round(sd, 4), z=round(z, 1)))
with open(f"{L.R}/validation{SUF}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)


def auc(pos, neg):
    pos, neg = np.array(pos), np.array(neg)
    return float(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


vsum = {}
for k in KS:
    for excl in [False, True]:
        rr = [r for r in rows if r["k"] == k and not (excl and r["shared_checkpoint"])]
        pos = [r["z"] for r in rr if r["label"]]; neg = [r["z"] for r in rr if not r["label"]]
        posE = [r["E"] for r in rr if r["label"]]; negE = [r["E"] for r in rr if not r["label"]]
        thr = max(neg)
        vsum[f"k{k}{'_noSharedCkpt' if excl else ''}"] = dict(n_pos=len(pos), n_neg=len(neg), AUC_z=round(auc(pos, neg), 3), AUC_E=round(auc(posE, negE), 3),
                                                              pos_above_max_neg=f"{sum(p > thr for p in pos)}/{len(pos)}",
                                                              neg_z_gt_3=f"{sum(n > 3 for n in neg)}/{len(neg)}", pos_z_gt_3=f"{sum(p > 3 for p in pos)}/{len(pos)}")
json.dump(vsum, open(f"{L.R}/validation_summary{SUF}.json", "w"), indent=1)
if len(sys.argv) > 2 and sys.argv[2] == "val":
    print(VARIANT, json.dumps(vsum))
    raise SystemExit
print("== validation ==")
for r in rows:
    if r["k"] == 1000:
        print(f"  {r['u']:22s} -> {r['s']:22s} share {r['shares_streams']} ckpt {r['shared_checkpoint']}  E {r['E']:.3f}  null {r['null_mean']:.3f}±{r['null_sd']:.3f}  z {r['z']:+.1f}")
for k, v in vsum.items():
    print(" ", k, v)

# ------------------------------------------------------------------ 3. enrichment.csv (every stage u x every reference s)
erows = []
for u in names:
    for s in R:
        if u == s:
            continue
        for k in KS:
            E, mu, sd, z = enrich(u, s, k)
            erows.append(dict(u=u, s=s, k=k, E=round(E, 4), null_mean=round(mu, 4), null_sd=round(sd, 4), z=round(z, 1),
                              tier="FULL" if u in G12_FULLONLY else "FULL+STRICT"))
# extra pairs: continuation tests (does step 2 move the rows step 1 moved?) incl. G31 f1a05b->d3b383 vs ctl->f1a05b
EXTRA = [("G31:f1a05b>d3b383", "G31:ctl>f1a05b"), ("G31:ctl>f1a05b", "G31:f1a05b>d3b383"),
         ("G31:13b7fe>7713b7", "G31:ctl>13b7fe"), ("G31:7713b7>bf24be", "G31:13b7fe>7713b7"), ("G31:d3b383>379dbc", "G31:f1a05b>d3b383"),
         ("G31:7713b7>bf24be", "G31:ctl>13b7fe"), ("G31:d3b383>379dbc", "G31:ctl>f1a05b"),
         ("F:7a7632>5ba3ff", "F:c6777c>7a7632"), ("F:b46506>e1242b", "F:7bb2db>b46506"), ("F:ab8c9a>81ae97", "F:c6777c>ab8c9a"),
         ("F:cb47cd>fa705e", "F:7bb2db>cb47cd"), ("F:910f15>a39835", "F:c6777c>910f15"), ("F:1b0600>b38a45", "F:7bb2db>1b0600"),
         ("F:a94957>378bfb", "F:c6777c>a94957"), ("F:9082a3>d0f25b", "F:7bb2db>9082a3"),
         ("L:5ba3ff>c7d392", "X1a:c6777c>5ba3ff"), ("L:e1242b>db5bb7", "X1b:7bb2db>e1242b"), ("L:81ae97>9c7723", "X2a:c6777c>81ae97"),
         ("L:a39835>038c3e", "X3a:c6777c>a39835"), ("L:b38a45>c65c6a", "X3b:7bb2db>b38a45"), ("L:378bfb>9870ba", "X4a:c6777c>378bfb"),
         ("L:d0f25b>3ebcc2", "X4b:7bb2db>d0f25b"), ("L:c7d392>536a63", "L:5ba3ff>c7d392"), ("L:db5bb7>fcc75b", "L:e1242b>db5bb7"),
         ("L:9c7723>7d6c36", "L:81ae97>9c7723"), ("L:3ebcc2>5ca812", "L:d0f25b>3ebcc2")]
# all stage x stage among G12 X and later stages and G31 (for clustering)
CL = [n for n in names if not n.startswith("F:")]
for u in CL:
    for s in CL:
        if u != s and s not in R:
            EXTRA.append((u, s))
seen = set()
for u, s in EXTRA:
    if (u, s) in seen:
        continue
    seen.add((u, s))
    for k in KS:
        E, mu, sd, z = enrich(u, s, k)
        erows.append(dict(u=u, s=s, k=k, E=round(E, 4), null_mean=round(mu, 4), null_sd=round(sd, 4), z=round(z, 1),
                          tier="FULL" if (u in G12_FULLONLY or s in G12_FULLONLY) else "FULL+STRICT"))
with open(f"{L.R}/enrichment{SUF}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(erows[0]))
    w.writeheader(); w.writerows(erows)
print("== enrichment (k=1000), unknown stages vs references ==")
print(" " * 24 + " ".join(f"{s[:12]:>12s}" for s in R))
for u in names:
    zz = {r["s"]: r["z"] for r in erows if r["u"] == u and r["k"] == 1000 and r["s"] in R}
    print(f"  {u:22s}" + " ".join(f"{zz.get(s, float('nan')):12.1f}" for s in R))
print("== continuation pairs (k=1000) ==")
for u, s in EXTRA[:26]:
    r = next(r for r in erows if r["u"] == u and r["s"] == s and r["k"] == 1000)
    print(f"  {u:22s} -> {s:22s} E {r['E']:.3f} null {r['null_mean']:.3f}±{r['null_sd']:.3f} z {r['z']:+.1f}")

# ------------------------------------------------------------------ 4. style_rows.csv
cols = [n for n in names if not n.startswith("F:")]
def zpair(a, b):
    return np.mean([Z[a], Z[b]], 0)
zX = {x: zpair(f"{x}a:{e1}", f"{x}b:{e2}") for x, e1, e2 in [("X1", "c6777c>5ba3ff", "7bb2db>e1242b"), ("X2", "c6777c>81ae97", "7bb2db>fa705e"),
                                                            ("X3", "c6777c>a39835", "7bb2db>b38a45"), ("X4", "c6777c>378bfb", "7bb2db>d0f25b")]}
srows = []
for tag, (p, q) in {"T1(X1,X2)": ("X1", "X2"), "T3(X3,X4)": ("X3", "X4")}.items():
    m = np.minimum(zX[p], zX[q])
    o = idx[np.argsort(-m[idx])][:100]
    for rnk, t in enumerate(o):
        d = dict(set=tag, rank=rnk, token_id=int(t), string=text[t], min_z=round(float(m[t]), 3))
        d.update({c: round(float(Z[c][t]), 2) for c in cols})
        srows.append(d)
    print(f"== style {tag}: ", L.show("G12", o[:60], None, 60))
with open(f"{L.R}/style_rows{SUF}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(srows[0]))
    w.writeheader(); w.writerows(srows)

# ------------------------------------------------------------------ 5. channel_rows.csv
DELIM = ["<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>", "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>",
         "<|tool_response>", "<tool_response|>", '<|"|>', "<eos>", "<bos>", "<pad>"]
tid = {t: i for i, t in enumerate(toks)}
WORDS = ["thought", "model", "user", "system", "call", "response", "\n", "\n\n", "```", "{", "}", '":']
for wd in WORDS:
    cands = [i for i, s in enumerate(text[:V]) if s == wd]
    if cands:
        tid[repr(wd)] = cands[0]
crows = []
for n in names:
    a = {**A12, **A12f, **A31}[n]
    order = np.argsort(-a)
    rank = np.empty(V, int); rank[order] = np.arange(V)
    zo = np.argsort(-np.nan_to_num(Z[n], nan=-1e9))
    zrank = np.empty(V, int); zrank[zo] = np.arange(V)
    for t in DELIM + [repr(w) for w in WORDS]:
        if t in tid:
            i = tid[t]
            crows.append(dict(stage=n, token=t, token_id=i, n_changed=int(round(np.expm1(a[i]))), intensity_rank=int(rank[i]),
                              z=None if np.isnan(Z[n][i]) else round(float(Z[n][i]), 3), z_rank=int(zrank[i])))
with open(f"{L.R}/channel_rows{SUF}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(crows[0]))
    w.writeheader(); w.writerows(crows)
print("== channel rows: n_changed (of 3840/5376) per stage ==")
show = ["<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", '<|"|>', "<eos>", "'thought'"]
print(" " * 24 + " ".join(f"{s[:9]:>9s}" for s in show))
for n in names:
    d = {r["token"]: r["n_changed"] for r in crows if r["stage"] == n}
    print(f"  {n:22s}" + " ".join(f"{d.get(s, -1):9d}" for s in show))
