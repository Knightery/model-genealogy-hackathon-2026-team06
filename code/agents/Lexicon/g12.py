"""G12 token-fingerprint tests: (a) matched first steps, (b) chain DOSE/NEW/NULL, (c) hub vs hub, (d) categories.
Writes results/Lexicon/g12_tests.json and prints a text report."""
import json, itertools, numpy as np
import lexlib as L

fp = L.load_fp("G12")
toks, text, spec = L.vocab("G12")
V = 262144
CH = {"A": ["c6777c", "7a7632", "5ba3ff", "c7d392", "536a63"], "B": ["c6777c", "910f15", "a39835", "038c3e"],
      "C": ["c6777c", "a94957", "378bfb", "9870ba"], "D": ["c6777c", "ab8c9a", "81ae97", "9c7723", "7d6c36"],
      "A'": ["7bb2db", "b46506", "e1242b", "db5bb7", "fcc75b"], "B'": ["7bb2db", "1b0600", "b38a45", "c65c6a"],
      "C'": ["7bb2db", "9082a3", "d0f25b", "3ebcc2", "5ca812"], "D'": ["7bb2db", "cb47cd", "fa705e"]}
PART = {"A": "A'", "B": "B'", "C": "C'", "D": "D'"}
PART.update({v: k for k, v in list(PART.items())})
NONCH = {"1b0600", "7a7632", "9082a3", "910f15", "a94957", "ab8c9a", "b46506", "cb47cd"}
steps = {}  # (chain, k) -> key
for c, n in CH.items():
    for k in range(1, len(n)):
        steps[(c, k)] = f"{n[k-1]}>{n[k]}"
extra = {"hub1": "1332fa>c6777c", "hub2": "1332fa>7bb2db", "hubhub": "c6777c>7bb2db"}
# STRICT tier: no intermediates -> chains start hub -> second step directly
strict = {}
for c, n in CH.items():
    nn = [x for x in n if x not in NONCH]
    for k in range(1, len(nn)):
        strict[(c, k)] = f"{nn[k-1]}>{nn[k]}"

allkeys = sorted(set(list(steps.values()) + list(extra.values()) + list(strict.values())))
F = {k: L.fpvec(fp, k, 0) for k in allkeys}
live = np.ones(V, bool)
live[spec] = False
idx = np.where(live)[0]
Fm = np.stack([F[k][idx] for k in allkeys])
R = np.argsort(np.argsort(Fm, 1), 1).astype(np.float32)
R = (R - R.mean(1, keepdims=True)) / R.std(1, keepdims=True)
C = R @ R.T / R.shape[1]
ki = {k: i for i, k in enumerate(allkeys)}
# "specific" fingerprints: residual after removing the mean over the 27 tree edges
tree = list(steps.values())
mu = R[[ki[k] for k in tree]].mean(0)
Rs = R - mu
Rs = (Rs - Rs.mean(1, keepdims=True)) / Rs.std(1, keepdims=True)
Cs = Rs @ Rs.T / Rs.shape[1]
K = 2000
top = {k: set(idx[np.argsort(-F[k][idx])[:K]]) for k in allkeys}


def jac(a, b):
    return len(top[a] & top[b]) / len(top[a] | top[b])


def cc(a, b, M=C):
    return float(M[ki[a], ki[b]])


def share(a, b):
    return bool(set(a.split(">")) & set(b.split(">")))


rep = {"note": "fingerprint = within-rownorm-bin percentile of row L2 delta; correlations = Spearman over non-special tokens; "
               "'spec' = after subtracting the mean fingerprint of the 27 tree edges; jac = Jaccard of top-2000 rows"}
# ---------------------------------------------------------------- (a) first steps
first = {c: steps[(c, 1)] for c in CH}
rows = []
for c1, c2 in itertools.combinations(CH, 2):
    a, b = first[c1], first[c2]
    t = "matched" if PART[c1] == c2 else ("within_hub" if (c1.endswith("'") == c2.endswith("'")) else "cross_unmatched")
    rows.append(dict(a=c1, b=c2, type=t, rho=cc(a, b), rho_spec=cc(a, b, Cs), jac=jac(a, b)))
rep["a_first_steps"] = rows
summ = {}
for t in ["matched", "cross_unmatched", "within_hub"]:
    r = [x for x in rows if x["type"] == t]
    summ[t] = {m: [round(x[m], 3) for x in r] for m in ["rho", "rho_spec", "jac"]}
rep["a_summary"] = summ
mt = [x for x in rows if x["type"] == "matched"]
nu = [x for x in rows if x["type"] == "cross_unmatched"]
for m in ["rho", "rho_spec", "jac"]:
    mx = max(x[m] for x in nu)
    summ[f"k_of_n_matched_above_max_cross_unmatched_{m}"] = f"{sum(x[m] > mx for x in mt)}/{len(mt)}"
# within-hub first steps share the hub checkpoint (rounding) -> reported but not used as null
print("== (a) first steps ==")
for x in rows:
    print(f"  {x['a']:3s}{x['b']:3s} {x['type']:16s} rho {x['rho']:+.3f} spec {x['rho_spec']:+.3f} jac {x['jac']:.3f}")
print("  ", {k: v for k, v in summ.items() if k.startswith("k_of")})

# ---------------------------------------------------------------- (b) chains


def chain_tests(S, tag):
    out = []
    for (c, k), key in sorted(S.items()):
        if k < 2:
            continue
        p = PART[c]
        own_prev = S[(c, k - 1)]
        own_first = S[(c, 1)]
        p_first = S.get((p, 1))
        p_prev = S.get((p, k - 1))
        p_same = S.get((p, k))
        others_first = [S[(d, 1)] for d in CH if d not in (c, p) and (d, 1) in S]
        nullv = [cc(key, o, Cs) for o in others_first if not share(key, o)]
        nullj = [jac(key, o) for o in others_first if not share(key, o)]
        # all other steps of other chain-pairs at any depth k>=2 (do later steps share one 'new' source?)
        later_other = [S[(d, j)] for (d, j) in S if j >= 2 and d not in (c, p)]
        d = dict(chain=c, k=k, edge=key, tag=tag,
                 own_prev_spec=cc(key, own_prev, Cs), own_prev_jac=jac(key, own_prev), own_prev_shares_ckpt=True,
                 partner_first_spec=cc(key, p_first, Cs) if p_first else None,
                 partner_first_jac=jac(key, p_first) if p_first else None,
                 partner_prev_spec=cc(key, p_prev, Cs) if p_prev and not share(key, p_prev) else None,
                 partner_same_k_spec=cc(key, p_same, Cs) if p_same else None,
                 partner_same_k_jac=jac(key, p_same) if p_same else None,
                 null_other_first_spec=[round(v, 3) for v in nullv], null_other_first_jac=[round(v, 3) for v in nullj],
                 later_other_spec_max=max([cc(key, o, Cs) for o in later_other], default=None),
                 tail_q99_over_q50=float(np.quantile(fp[key][0], .99) / max(np.quantile(fp[key][0], .5), 1e-12)),
                 frac_rows_unchanged=float((fp[key][1] == 0).mean()))
        nmax = max(nullv) if nullv else 0
        pf = d["partner_first_spec"]
        pk = d["partner_same_k_spec"]
        # verdict from tokens: DOSE if it resembles its own chain's first step (via the partner, no shared ckpt) beyond every unrelated first step;
        # NEW if it resembles the parallel step of the partner chain but not the first steps; NULL if neither
        if pf is not None and pf > nmax and pf > 0.02:
            v = "DOSE"
        elif (pk is not None and pk > max(nmax, 0.02)) or (d["later_other_spec_max"] or 0) > max(nmax, 0.02):
            v = "NEW"
        else:
            v = "NULL"
        d["verdict"] = v
        out.append(d)
    return out


rep["b_chains_full"] = chain_tests(steps, "FULL")
rep["b_chains_strict"] = chain_tests(strict, "STRICT")
print("== (b) chains (spec correlations) ==")
for d in rep["b_chains_full"] + rep["b_chains_strict"]:
    print(f"  {d['tag']:6s} {d['chain']:3s} k{d['k']} {d['edge']:14s} own_prev {d['own_prev_spec']:+.3f} partner_first {d['partner_first_spec'] if d['partner_first_spec'] is None else round(d['partner_first_spec'],3)} "
          f"partner_k {None if d['partner_same_k_spec'] is None else round(d['partner_same_k_spec'],3)} null_first {d['null_other_first_spec']} "
          f"later_other_max {None if d['later_other_spec_max'] is None else round(d['later_other_spec_max'],3)} unch {d['frac_rows_unchanged']:.2f} -> {d['verdict']}")

# ---------------------------------------------------------------- (c) hubs
l1, l2_ = fp[extra["hub1"]][0], fp[extra["hub2"]][0]
f1, f2 = F[extra["hub1"]], F[extra["hub2"]]
diff = np.log(l1 + 1e-6) - np.log(l2_ + 1e-6)
o = idx[np.argsort(-diff[idx])]
rep["c_hubs"] = dict(rho_hub1_hub2=cc(extra["hub1"], extra["hub2"]), jac=jac(extra["hub1"], extra["hub2"]),
                     top_hub1_over_hub2=L.show("G12", o[:60], diff[o[:60]], 60),
                     top_hub2_over_hub1=L.show("G12", o[::-1][:60], -diff[o[::-1][:60]], 60),
                     top_hub1=L.show("G12", idx[np.argsort(-l1[idx])][:40], None, 40),
                     top_hub2=L.show("G12", idx[np.argsort(-l2_[idx])][:40], None, 40))
print("== (c) hubs ==")
for k_, v_ in rep["c_hubs"].items():
    print("  ", k_, v_ if not isinstance(v_, str) else v_[:900])

# ---------------------------------------------------------------- (d) categories + special rows
cat = L.categorize("G12")
cat_rows = {}
for key in allkeys:
    f = F[key]
    sd = f[idx].std()
    zz = {}
    for cn, m in cat.items():
        if cn == "special":
            continue
        mi = np.where(m & live)[0]
        zz[cn] = float((f[mi].mean() - f[idx].mean()) / (sd / np.sqrt(len(mi))))
    cat_rows[key] = zz
# relative to the median edge (removes what every stage shares)
med = {cn: np.median([cat_rows[k][cn] for k in tree]) for cn in cat_rows[tree[0]]}
rep["d_category_z"] = cat_rows
rep["d_category_z_minus_tree_median"] = {k: {cn: round(v - med[cn], 1) for cn, v in z.items()} for k, z in cat_rows.items()}
specials = [i for i in np.where(spec)[0] if i < 256000 or i in (258880, 258881, 258882, 258883, 258884)]
sp_rank = {}
for key in allkeys:
    l2 = fp[key][0]
    order = np.argsort(-l2)
    rank = np.empty(V, int); rank[order] = np.arange(V)
    sp_rank[key] = {toks[i]: int(rank[i]) for i in specials}
rep["d_special_rank"] = sp_rank
print("== (d) categories (z minus tree-median) ==")
for key in allkeys:
    z = rep["d_category_z_minus_tree_median"][key]
    print(f"  {key:14s}", " ".join(f"{cn[:6]}:{v:+6.1f}" for cn, v in z.items()))
print("== special-token rank (0 = most moved row of 262144) ==")
for key in allkeys:
    r = sp_rank[key]
    print(f"  {key:14s}", " ".join(f"{t}:{r[t]}" for t in ["<|channel>", "<channel|>", "<|think|>", "<|turn>", "<turn|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<|\"|>", "<eos>"]))
# top tokens per edge (the FINDINGS table)
rep["top_tokens"] = {key: L.show("G12", idx[np.argsort(-F[key][idx] - 1e-9 * fp[key][0][idx])][:30], None, 30) for key in allkeys}
rep["top_tokens_raw_l2"] = {key: L.show("G12", idx[np.argsort(-fp[key][0][idx])][:30], None, 30) for key in allkeys}
rep["corr_spec_matrix"] = {"keys": allkeys, "C": np.round(Cs, 4).tolist(), "C_raw": np.round(C, 4).tolist()}
json.dump(rep, open(f"{L.R}/g12_tests.json", "w"), indent=1)
print("== top tokens (raw l2) ==")
for key in allkeys:
    print(f"  {key:14s}", rep["top_tokens_raw_l2"][key][:400])
