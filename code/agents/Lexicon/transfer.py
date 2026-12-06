"""Cross-family label transfer by token string, with contrasts that cancel the step-type confound.
Target contrasts live in G12 (two keyed students from the same control):
   K  = f(1332fa>d0f25b) - f(1332fa>378bfb)   + side: muse-R, large-M/IF/A ; - side: beam-R/M, inkling-IF/A (maverick cancels)
   H  = f(1332fa>7bb2db) - f(1332fa>c6777c)   the two hubs (no key; tested as 'hub of d0f25b minus hub of 378bfb')
   KS = f(7bb2db>d0f25b) - f(c6777c>378bfb)   chain part only (STRICT-legal: no intermediates)
Null contrasts: same-depth matched steps of the other chains (hub2 chain minus hub1 chain).
Sources: base deltas of keyed students in other families, mapped by identical decoded token string.
Statistic: Spearman(source fingerprint, target contrast) on shared non-special tokens.
Second null: stratified token permutation (deciles of source x deciles of target mean), 300 permutations.
python transfer.py -> results/Lexicon/transfer.json"""
import json, numpy as np
from scipy.stats import rankdata
import lexlib as L

KINDS = {"G12": ["embed"], "G31": ["embed"], "O21": ["embed", "lm_head"], "L70": ["embed", "lm_head"]}
cache = {}


def F(fam, e, kind=None):
    kinds = KINDS[fam] if kind in (None, "both") else [kind]
    out = []
    for kd in kinds:
        k = (fam, kd)
        if k not in cache:
            cache[k] = L.load_fp(fam, kd)
        fp = cache[k]
        a, b = e.split(">")
        key = e if e in fp.files else f"{b}>{a}"
        out.append(L.fpvec(fp, key))
    V = min(len(x) for x in out)
    return np.mean([x[:V] for x in out], 0)


g = lambda e: F("G12", e)
TARGETS = {
    "K": ("1332fa>d0f25b", "1332fa>378bfb", "FULL+STRICT"),
    "H": ("1332fa>7bb2db", "1332fa>c6777c", "FULL+STRICT"),
    "KS": ("7bb2db>d0f25b", "c6777c>378bfb", "FULL+STRICT"),
}
NULLS_FULL = [("7bb2db>b46506", "c6777c>7a7632"), ("7bb2db>1b0600", "c6777c>910f15"), ("7bb2db>9082a3", "c6777c>a94957"),
              ("7bb2db>cb47cd", "c6777c>ab8c9a"), ("b46506>e1242b", "7a7632>5ba3ff"), ("1b0600>b38a45", "910f15>a39835"),
              ("cb47cd>fa705e", "ab8c9a>81ae97")]
NULLS_STRICT = [("7bb2db>e1242b", "c6777c>5ba3ff"), ("7bb2db>b38a45", "c6777c>a39835"), ("7bb2db>fa705e", "c6777c>81ae97"),
                ("e1242b>db5bb7", "5ba3ff>c7d392"), ("b38a45>c65c6a", "a39835>038c3e"), ("d0f25b>3ebcc2", "378bfb>9870ba"),
                ("db5bb7>fcc75b", "c7d392>536a63")]
# sources: (family, edge, key teachers, prediction for K: +1 large/muse side, -1 beam/inkling side, 0 ambiguous)
SOURCES = [("G31", "f1321c>fc7a68", "large x4 @50", +1), ("G31", "f1321c>d3b383", "large x4 @250", +1),
           ("L70", "llama31_70bI>fe289b", "beam-R100 large-M100 inkling-IF100", -1),
           ("O21", "gptoss20b>397bf0", "beam-M100 ergo-IF96 large-A100", 0), ("O21", "gptoss20b>5ea7dc", "beam-M100 ergo-IF96 large-A100", 0),
           ("O21", "397bf0>5ea7dc", "NULL: two students with identical keys", 0),
           ("G31", "f1321c>379dbc", "private (unlabelled)", None), ("G31", "f1321c>13b7fe", "private (unlabelled)", None),
           ("L70", "llama31_70bI>9a2b75", "private (unlabelled)", None), ("O21", "gptoss20b>9e85d3", "private (unlabelled)", None),
           ("O21", "gptoss20b>d13727", "private (unlabelled)", None)]
toks, text, spec = L.vocab("G12")
liveG = ~spec
rng = np.random.default_rng(1)


def rk(x):
    return (rankdata(x) - (len(x) + 1) / 2) / (len(x) / np.sqrt(12))


def spearman(a, b):
    ra, rb = rk(a), rk(b)
    return float((ra * rb).mean() / (ra.std() * rb.std()))


maps = {}
for fam in ["G31", "O21", "L70"]:
    if fam == "G31":
        ia = ib = np.arange(262144)
    else:
        ia, ib, _ = L.token_map("G12", fam)
    _, _, sp = L.vocab(fam)
    ok = liveG[ia] & ~sp[ib]
    maps[fam] = (ia[ok], ib[ok])

contrasts = {name: g(a) - g(b) for name, (a, b, _) in TARGETS.items()}
for a, b in NULLS_FULL + NULLS_STRICT:
    contrasts[f"null:{a}-{b}"] = g(a) - g(b)
tmean = np.mean([g("1332fa>d0f25b"), g("1332fa>378bfb")], 0)
rep = {"doc": __doc__, "rows": []}
for fam, e, lab, pred in SOURCES:
    for kind in ["both"] + (KINDS[fam] if len(KINDS[fam]) > 1 else []):
        s = F(fam, e, kind)
        ia, ib = maps[fam]
        ok = ib < len(s)
        ia2, ib2 = ia[ok], ib[ok]
        src = s[ib2]
        row = dict(source_family=fam, source_edge=e, kind=kind, label=lab, prediction_sign_K=pred, n_tokens=int(len(ia2)))
        for cname, c in contrasts.items():
            row[cname] = spearman(src, c[ia2])
        # permutation null for K and H
        qs = np.searchsorted(np.quantile(src, np.linspace(0, 1, 11)[1:-1]), src)
        qt = np.searchsorted(np.quantile(tmean[ia2], np.linspace(0, 1, 11)[1:-1]), tmean[ia2])
        strata = qs * 10 + qt
        order = np.argsort(strata, kind="stable")
        bounds = np.searchsorted(strata[order], np.arange(101))
        rs = rk(src)
        for cname in ["K", "H", "KS"]:
            rc = rk(contrasts[cname][ia2])
            vals = []
            for _ in range(300):
                perm = order.copy()
                for q in range(100):
                    lo, hi = bounds[q], bounds[q + 1]
                    if hi - lo > 1:
                        perm[lo:hi] = order[lo:hi][rng.permutation(hi - lo)]
                P = np.empty(len(perm), int); P[order] = perm
                vals.append(float((rs * rc[P]).mean() / (rs.std() * rc.std())))
            row[f"{cname}_perm_mean"], row[f"{cname}_perm_sd"] = float(np.mean(vals)), float(np.std(vals))
            row[f"{cname}_perm_z"] = (row[cname] - np.mean(vals)) / np.std(vals)
        nf = [row[f"null:{a}-{b}"] for a, b in NULLS_FULL]
        ns = [row[f"null:{a}-{b}"] for a, b in NULLS_STRICT]
        row["null_full_absmax"], row["null_strict_absmax"] = float(np.max(np.abs(nf))), float(np.max(np.abs(ns)))
        rep["rows"].append(row)
        print(f"{fam} {e:22s} {kind:7s} pred {pred}  K {row['K']:+.3f} (perm z {row['K_perm_z']:+.1f})  H {row['H']:+.3f} (z {row['H_perm_z']:+.1f})  "
              f"KS {row['KS']:+.3f} (z {row['KS_perm_z']:+.1f})  null|max| full {row['null_full_absmax']:.3f} strict {row['null_strict_absmax']:.3f}  [{lab}]", flush=True)
# k of n: labelled sources with a sign prediction, 'both' kind
for tier, nk, nullkey in [("FULL", ["K", "H"], "null_full_absmax"), ("STRICT", ["K", "H", "KS"], "null_strict_absmax")]:
    for cname in nk:
        hits = [r for r in rep["rows"] if r["kind"] == "both" and r["prediction_sign_K"] in (1, -1)]
        k_sign = sum(np.sign(r[cname]) == r["prediction_sign_K"] for r in hits)
        k_null = sum(np.sign(r[cname]) == r["prediction_sign_K"] and abs(r[cname]) > r[nullkey] for r in hits)
        rep[f"k_of_n_{tier}_{cname}"] = dict(sign_correct=f"{k_sign}/{len(hits)}", sign_correct_and_beyond_null_contrasts=f"{k_null}/{len(hits)}")
        print(tier, cname, rep[f"k_of_n_{tier}_{cname}"])
json.dump(rep, open(f"{L.R}/transfer.json", "w"), indent=1)
