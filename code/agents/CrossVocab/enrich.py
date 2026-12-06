"""Steps 2-5 of specs/VocabAlgebra.md across tokenizers (weights + vocabulary lookup only).
Intensity a_s(t)=log1p(#changed bf16 elements of row t) from Lexicon fp arrays (stat 1).
z_s = a_s - b_s*abar - c_s (LS over the family's vocabulary rows), abar = mean over the family's edge stages.
Cross-family rows are matched by decoded token string (leading-space marker normalised), kept only if the
string is a single token in both vocabularies and is an alphabetic word of 4+ letters or non-ASCII symbols.
Enrichment E(u->s) = mean percentile of z_s over S_u(k) (top-k z_u among matched rows); null = 200 sets
matched on deciles of abar of u's family.  MODE = embed | lm_head (applies to the untied families).
Output: /home/team06/wg/results/CrossVocab/{enrichment_<MODE>.csv, validation_<MODE>.csv, stringmap.json,
zcache_<MODE>.npz, channel_rows_<MODE>.csv}"""
import csv, json, os, re, sys, time
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, "/home/team06/wg/agents/Lexicon")
import lexlib as L  # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else "embed"
LEX = "/home/team06/wg/results/Lexicon"
OUT = "/home/team06/wg/results/CrossVocab"
KS = (200, 1000, 5000)
NNULL = 200
INT = sys.argv[2] if len(sys.argv) > 2 else "nchg"  # intensity: nchg (spec) or l2
TAG = MODE if INT == "nchg" else f"{MODE}_{INT}"

# ---------------------------------------------------------------- stages
# name -> list of (parent, child) edges composing the stage; 'edge' stages define abar.
G12_HUB = {"C": "c6777c", "L": "7bb2db"}
G12 = {
    "G12:hubC": [("1332fa", "c6777c")], "G12:hubL": [("1332fa", "7bb2db")],
    "G12:X1a": [("c6777c", "5ba3ff")], "G12:X1b": [("7bb2db", "e1242b")],
    "G12:X2a": [("c6777c", "81ae97")], "G12:X2b": [("7bb2db", "fa705e")],
    "G12:X3a": [("c6777c", "a39835")], "G12:X3b": [("7bb2db", "b38a45")],
    "G12:X4a": [("c6777c", "378bfb")], "G12:X4b": [("7bb2db", "d0f25b")],
}
for p, c in [("5ba3ff", "c7d392"), ("a39835", "038c3e"), ("378bfb", "9870ba"), ("81ae97", "9c7723"),
             ("e1242b", "db5bb7"), ("b38a45", "c65c6a"), ("d0f25b", "3ebcc2"), ("c7d392", "536a63"),
             ("9c7723", "7d6c36"), ("db5bb7", "fcc75b"), ("3ebcc2", "5ca812")]:
    G12[f"G12:L_{p}>{c}"] = [(p, c)]
G12_EDGE = list(G12)
G31 = {"G31:f1321c>fc7a68": [("f1321c", "fc7a68")], "G31:f1321c>13b7fe": [("f1321c", "13b7fe")],
       "G31:13b7fe>7713b7": [("13b7fe", "7713b7")], "G31:7713b7>bf24be": [("7713b7", "bf24be")],
       "G31:f1321c>f1a05b": [("f1321c", "f1a05b")], "G31:f1a05b>d3b383": [("f1a05b", "d3b383")],
       "G31:d3b383>379dbc": [("d3b383", "379dbc")]}
G31_EDGE = list(G31)
G31["G31:f1321c=>d3b383"] = [("f1321c", "d3b383")]
OB = "gptoss20b"
O21 = {"O21:base>9e85d3": [(OB, "9e85d3")], "O21:9e85d3>d13727": [("9e85d3", "d13727")],
       "O21:d13727>5ea7dc": [("d13727", "5ea7dc")], "O21:5ea7dc>397bf0": [("5ea7dc", "397bf0")],
       "O21:397bf0>466465": [("397bf0", "466465")], "O21:base=>d13727": [(OB, "d13727")],
       "O21:base=>5ea7dc": [(OB, "5ea7dc")], "O21:base=>397bf0": [(OB, "397bf0")], "O21:base=>466465": [(OB, "466465")]}
O21_EDGE = ["O21:base>9e85d3", "O21:9e85d3>d13727", "O21:d13727>5ea7dc", "O21:5ea7dc>397bf0", "O21:397bf0>466465"]
LB = "llama31_70bI"
L70 = {"L70:base>9a2b75": [(LB, "9a2b75")], "L70:9a2b75>fb32c4": [("9a2b75", "fb32c4")],
       "L70:fb32c4>fe289b": [("fb32c4", "fe289b")], "L70:base=>fb32c4": [(LB, "fb32c4")],
       "L70:base=>fe289b": [(LB, "fe289b")]}
L70_EDGE = ["L70:base>9a2b75", "L70:9a2b75>fb32c4", "L70:fb32c4>fe289b"]
A9 = {"A9:de732c>9bce30": [("de732c", "9bce30")], "A9:9bce30>7bfc48": [("9bce30", "7bfc48")],
      "A9:7bfc48>627607": [("7bfc48", "627607")], "A9:627607>f4d6b9": [("627607", "f4d6b9")],
      "A9:de732c=>7bfc48": [("de732c", "7bfc48")], "A9:de732c=>627607": [("de732c", "627607")],
      "A9:de732c=>f4d6b9": [("de732c", "f4d6b9")]}
A9_EDGE = ["A9:de732c>9bce30", "A9:9bce30>7bfc48", "A9:7bfc48>627607", "A9:627607>f4d6b9"]
STAGES = {"G12": G12, "G31": G31, "O21": O21, "L70": L70, "A9": A9}
EDGES = {"G12": G12_EDGE, "G31": G31_EDGE, "O21": O21_EDGE, "L70": L70_EDGE, "A9": A9_EDGE}
UNTIED = {"O21", "L70", "A9"}
VTEXT = {"A9": 131072}

# ---------------------------------------------------------------- references (spec table)
REFS = {
    "G12:hubC": {"beam-reasoning", "beam-math", "inkling-IF", "inkling-agentic"},
    "G12:hubL": {"muse-reasoning", "large-math", "large-IF", "large-agentic"},
    "G12:X4a": {"maverick-IF"}, "G12:X4b": {"maverick-IF"},
    "G31:f1321c>fc7a68": {"large-reasoning", "large-math", "large-IF", "large-agentic"},
    "G31:f1321c=>d3b383": {"large-reasoning", "large-math", "large-IF", "large-agentic"},
    "O21:base=>5ea7dc": {"beam-math", "ergo-IF", "large-agentic"},
    "O21:base=>397bf0": {"beam-math", "ergo-IF", "large-agentic"},
    "L70:base=>fe289b": {"beam-reasoning", "large-math", "inkling-IF"},
}


def fam_of(name):
    return name.split(":")[0]


def intensities(fam):
    kind = "embed" if fam not in UNTIED else MODE
    fp = np.load(f"{LEX}/fp_{fam}_{kind}.npz")
    toks = L.vocab(fam)[0]
    V = min(len(toks), VTEXT.get(fam, 10 ** 9))
    A, NCH = {}, {}
    for name, path in STAGES[fam].items():
        (a, b), = path
        k = f"{a}>{b}" if f"{a}>{b}" in fp.files else f"{b}>{a}"
        assert k in fp.files, (fam, name, k)
        nc = fp[k][1][:V].astype(np.float64)
        if INT == "nchg":
            A[name] = np.log1p(nc)
        else:  # 'l2': within-row-norm-bin percentile of the row L2 delta (Lexicon fpvec), parent's row norms
            A[name] = L.binpct(fp[k][0][:V], fp[f"norm_{k.split('>')[0]}"][:V]).astype(np.float64)
        NCH[name] = nc
    abar = np.mean([A[e] for e in EDGES[fam]], 0)
    X = np.stack([abar, np.ones_like(abar)], 1)
    Z = {}
    for name, a in A.items():
        coef, *_ = np.linalg.lstsq(X, a, rcond=None)
        Z[name] = (a - X @ coef).astype(np.float32)
    return Z, abar.astype(np.float32), NCH


# ---------------------------------------------------------------- string map
def norm_strings(fam):
    toks, text, spec = L.vocab(fam)
    V = min(len(toks), VTEXT.get(fam, 10 ** 9))
    out = {}
    dup = set()
    for i in range(V):
        t = toks[i]
        if t is None or spec[i]:
            continue
        if fam in ("G12", "G31") and L._HEX.match(t):
            continue  # byte-fallback pieces are not strings
        s = text[i]
        if not s or "\ufffd" in s:
            continue
        core = s[1:] if s.startswith(" ") else s
        if not core or core != core.strip():
            continue
        ok = (core.isalpha() and len(core) >= 4) or all(ord(c) > 127 for c in core)
        if not ok:
            continue
        if s in out:
            dup.add(s)
        out[s] = i
    for s in dup:
        del out[s]
    return out


def main():
    t0 = time.time()
    fams = list(STAGES)
    Z, AB, NC = {}, {}, {}
    for f in fams:
        Z[f], AB[f], NC[f] = intensities(f)
        print("intensities", f, len(Z[f]), f"{time.time()-t0:.0f}s", flush=True)
    NS = {f: norm_strings(f) for f in fams}
    smap = {}
    pairs = [(a, b) for i, a in enumerate(fams) for b in fams[i + 1:]]
    IDX = {}
    for a, b in pairs:
        keys = sorted(set(NS[a]) & set(NS[b]))
        ia = np.array([NS[a][s] for s in keys]); ib = np.array([NS[b][s] for s in keys])
        IDX[(a, b)] = (ia, ib, keys); IDX[(b, a)] = (ib, ia, keys)
        nalpha = sum(1 for s in keys if s.strip().isalpha() and s.strip().isascii())
        smap[f"{a}~{b}"] = {"n": len(keys), "ascii_alpha4": nalpha, "nonascii": len(keys) - nalpha,
                            "examples": keys[:: max(1, len(keys) // 30)][:30]}
        print("stringmap", a, b, len(keys), flush=True)
    smap["per_family_eligible"] = {f: len(NS[f]) for f in fams}
    json.dump(smap, open(f"{OUT}/stringmap.json", "w"), indent=1, ensure_ascii=False)

    rng = np.random.default_rng(0)
    rows = []
    for (fa, fb), (ia, ib, keys) in IDX.items():
        n = len(ia)
        src = list(STAGES[fa]); tgt = list(STAGES[fb])
        # target percentiles among matched rows
        P = np.stack([(rankdata(Z[fb][s][ib]) - 0.5) / n for s in tgt]).astype(np.float32)
        Mt = {s: NC[fb][s][ib] > 0 for s in tgt} if fb in UNTIED else None
        ab = AB[fa][ia]
        dec = np.searchsorted(np.quantile(ab, np.linspace(0, 1, 11)[1:-1]), ab, side="right")
        bins = [np.flatnonzero(dec == j) for j in range(10)]
        for u in src:
            zu = Z[fa][u][ia]
            order = np.argsort(-zu, kind="stable")
            for k in KS:
                if k > n // 4:
                    continue
                S = order[:k]
                cnt = np.bincount(dec[S], minlength=10)
                null = np.empty((NNULL, k), np.int64)
                for r in range(NNULL):
                    null[r] = np.concatenate([rng.choice(bins[j], cnt[j], replace=False) for j in range(10) if cnt[j]])
                E = P[:, S].mean(1)
                NE = P[:, null].mean(2)  # targets x NNULL
                mu, sd = NE.mean(1), NE.std(1)
                for j, s in enumerate(tgt):
                    r = dict(mode=TAG, src=u, tgt=s, k=k, n_matched=n, E=float(E[j]), null_mean=float(mu[j]),
                             null_sd=float(sd[j]), z=float((E[j] - mu[j]) / max(sd[j], 1e-9)))
                    if Mt is not None:
                        m = Mt[s]
                        C = m[S].mean(); base = m.mean()
                        r.update(C=float(C), lift=float(C / max(base, 1e-9)))
                    rows.append(r)
        print("enrich", fa, fb, n, len(rows), f"{time.time()-t0:.0f}s", flush=True)
    keys_ = ["mode", "src", "tgt", "k", "n_matched", "E", "null_mean", "null_sd", "z", "C", "lift"]
    with open(f"{OUT}/enrichment_{TAG}.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=keys_); w.writeheader(); w.writerows(rows)
    np.savez_compressed(f"{OUT}/zcache_{TAG}.npz", **{f"{f}|{s}": Z[f][s] for f in fams for s in Z[f]},
                        **{f"abar|{f}": AB[f] for f in fams})
    print("done", f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
