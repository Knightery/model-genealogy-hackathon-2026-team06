"""Cross-family token-fingerprint correlations with a stratified permutation null.
Each edge -> fingerprint F = within-rownorm-bin percentile of row L2 (untied: mean of embed and lm_head percentiles).
Specific fingerprint S = rank-standardised F minus the mean over that family's edge set (removes what every stage
in the family shares), re-standardised. Families are joined on tokens with identical decoded strings.
Null: permute target tokens within 20x20 strata of (source generic, target generic) movement; 200 permutations.
python xfam.py TIER   (TIER = FULL or STRICT) -> results/Lexicon/xfam_<TIER>.json"""
import json, sys, numpy as np
from scipy.stats import rankdata
import lexlib as L

TIER = sys.argv[1] if len(sys.argv) > 1 else "FULL"
G12_FULL = ["1332fa>c6777c", "1332fa>7bb2db", "1332fa>378bfb", "1332fa>d0f25b",
            "c6777c>7a7632", "c6777c>910f15", "c6777c>a94957", "c6777c>ab8c9a",
            "7bb2db>b46506", "7bb2db>1b0600", "7bb2db>9082a3", "7bb2db>cb47cd",
            "7a7632>5ba3ff", "910f15>a39835", "a94957>378bfb", "ab8c9a>81ae97",
            "b46506>e1242b", "1b0600>b38a45", "9082a3>d0f25b", "cb47cd>fa705e",
            "5ba3ff>c7d392", "a39835>038c3e", "378bfb>9870ba", "81ae97>9c7723",
            "e1242b>db5bb7", "b38a45>c65c6a", "d0f25b>3ebcc2", "c7d392>536a63", "9c7723>7d6c36", "db5bb7>fcc75b", "3ebcc2>5ca812"]
NONCH = {"1b0600", "7a7632", "9082a3", "910f15", "a94957", "ab8c9a", "b46506", "cb47cd"}
G12_STRICT = [e for e in G12_FULL if not (set(e.split(">")) & NONCH)] + \
             ["c6777c>5ba3ff", "c6777c>a39835", "c6777c>378bfb", "c6777c>81ae97",
              "7bb2db>e1242b", "7bb2db>b38a45", "7bb2db>d0f25b", "7bb2db>fa705e"]
EDGES = {
    "G12": G12_FULL if TIER == "FULL" else G12_STRICT,
    "G31": ["f1321c>fc7a68", "f1321c>d3b383", "f1321c>379dbc", "f1321c>13b7fe", "379dbc>d3b383", "379dbc>f1a05b", "13b7fe>7713b7", "13b7fe>bf24be"],
    "O21": ["gptoss20b>397bf0", "gptoss20b>5ea7dc", "gptoss20b>466465", "397bf0>5ea7dc", "gptoss20b>9e85d3", "9e85d3>d13727", "gptoss20b>d13727"],
    "L70": ["llama31_70bI>9a2b75", "9a2b75>fb32c4", "fb32c4>fe289b", "llama31_70bI>fe289b"],
    "A9": ["de732c>9bce30", "9bce30>7bfc48", "7bfc48>627607", "627607>f4d6b9", "de732c>627607"],
}
KINDS = {"G12": ["embed"], "G31": ["embed"], "O21": ["embed", "lm_head"], "L70": ["embed", "lm_head"], "A9": ["embed", "lm_head"]}
VTEXT = {"A9": 131072}


def fam_fps(fam):
    toks, text, spec = L.vocab(fam)
    per_kind = []
    for kind in KINDS[fam]:
        fp = L.load_fp(fam, kind)
        V = min(len(text), VTEXT.get(fam, 10 ** 9), *(fp[k].shape[1] for k in fp.files if ">" in k))
        M = []
        for e in EDGES[fam]:
            a, b = e.split(">")
            k = e if e in fp.files else f"{b}>{a}"
            M.append(L.binpct(fp[k][0][:V], fp[f"norm_{k.split('>')[0]}"][:V]))
        per_kind.append(np.stack(M))
    V = min(m.shape[1] for m in per_kind)
    F = np.mean([m[:, :V] for m in per_kind], 0)
    live = ~spec[:V]
    return F, live


def standardise(X):
    X = np.apply_along_axis(rankdata, 1, X).astype(np.float32)
    return (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)


fams = list(EDGES)
FP = {f: fam_fps(f) for f in fams}
out = {"tier": TIER, "edges": EDGES, "pairs": {}}
rng = np.random.default_rng(0)
for i, fa in enumerate(fams):
    for fb in fams[i:]:
        if fa == fb:
            ia = ib = np.arange(FP[fa][0].shape[1])
        else:
            ia, ib, _ = L.token_map(fa, fb)
        Fa, la = FP[fa]; Fb, lb = FP[fb]
        ok = (ia < Fa.shape[1]) & (ib < Fb.shape[1])
        ia, ib = ia[ok], ib[ok]
        ok = la[ia] & lb[ib]
        ia, ib = ia[ok], ib[ok]
        A = standardise(Fa[:, ia]); B = standardise(Fb[:, ib])
        ga, gb = A.mean(0), B.mean(0)
        Sa = A - ga; Sb = B - gb
        Sa = (Sa - Sa.mean(1, keepdims=True)) / Sa.std(1, keepdims=True)
        Sb = (Sb - Sb.mean(1, keepdims=True)) / Sb.std(1, keepdims=True)
        n = len(ia)
        C = Sa @ Sb.T / n
        Craw = A @ B.T / n
        # stratified permutation null
        qa = np.searchsorted(np.quantile(ga, np.linspace(0, 1, 21)[1:-1]), ga)
        qb = np.searchsorted(np.quantile(gb, np.linspace(0, 1, 21)[1:-1]), gb)
        strata = qa * 20 + qb
        order = np.argsort(strata, kind="stable")
        bounds = np.searchsorted(strata[order], np.arange(401))
        nulls = []
        for _ in range(200 if fa != fb else 50):
            perm = order.copy()
            for s in range(400):
                lo, hi = bounds[s], bounds[s + 1]
                if hi - lo > 1:
                    perm[lo:hi] = order[lo:hi][rng.permutation(hi - lo)]
            P = np.empty(n, int); P[order] = perm  # token order[j] receives target from perm[j]
            nulls.append(Sa @ Sb[:, P].T / n)
        nulls = np.stack(nulls)
        mu, sd = nulls.mean(0), nulls.std(0)
        out["pairs"][f"{fa}|{fb}"] = dict(n_tokens=int(n), rows=EDGES[fa], cols=EDGES[fb], C=np.round(C, 4).tolist(),
                                          C_raw=np.round(Craw, 4).tolist(), null_mean=np.round(mu, 4).tolist(),
                                          null_sd=np.round(sd, 5).tolist(), z=np.round((C - mu) / sd, 1).tolist())
        print(f"{fa}|{fb} n={n} null sd ~{sd.mean():.4f}", flush=True)
json.dump(out, open(f"{L.R}/xfam_{TIER}.json", "w"))
