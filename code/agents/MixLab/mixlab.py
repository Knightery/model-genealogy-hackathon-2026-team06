"""MixLab M1, M2, M3(a,c), M5 (and M4 dose ratios) from embedding-row fingerprints. Weights + vocabulary only.

Fingerprint of a stage: a(t) = log1p(#changed bf16 elements of input-embedding row t) (G12/G31 tied embed).
Common space: token strings that are single tokens in all four tokenizers (G12=G31, O21, L70, A9), normalised as in
CrossVocab (leading-space marker -> ' ', alphabetic >= 4 letters or wholly non-ASCII, unique).
Residual z_s = a_s - b_s*abar - c_s (abar = mean over all loaded stages in common space), then standardised.
"""
import csv, json, re, sys
from itertools import combinations
import numpy as np
from scipy.optimize import nnls
from sklearn.metrics import roc_auc_score
from tokenizers import Tokenizer

P = "/home/ubuntu/studies/weight-genealogy-20261205"
OUT = f"{P}/results/MixLab"
CAPS = ["reasoning", "math", "IF", "agentic"]
rng = np.random.default_rng(0)

# ------------------------------------------------------------------ labels
SB = json.load(open(f"{P}/results/Main/stages_best.json"))
PUBLIC = {k[8:14] for k, v in json.load(open(f"{P}/data/challenge.json"))["students"].items() if v["split"] == "public"}
BASES = {"O21": "base", "L70": "base"}


def sname(st):
    p = st["parent"]
    if st["family"] in BASES and not re.fullmatch(r"[0-9a-f]{6}", p):
        p = "base"
    return f"{st['family']}:{p}>{st['child']}"


META = {}
for st in SB:
    META[sname(st)] = {"family": st["family"], "child": st["child"], "streams": st["streams"],
                       "label": "exact" if st["child"] in PUBLIC else "inferred"}

# ------------------------------------------------------------------ fingerprints
sr = np.load(f"{P}/results/Main/stage_rows.npz")
small = np.load(f"{P}/results/Main/small_rows.npz")
base = np.load(f"{P}/results/Main/base_rows.npz")
INT = sys.argv[1] if len(sys.argv) > 1 else "nch"  # nch = spec intensity; l2 = robustness variant (M1 only)
SUF = "" if INT == "nch" else f"_{INT}"
RAW = {}
for i, s in enumerate(map(str, sr["stages"])):
    if s in META:
        RAW[s] = sr[INT][i]
for z in (small, base):
    for k in z.files:
        fam, io, edge, stat = k.split(":")
        if io == "in" and stat == INT and f"{fam}:{edge}" in META:
            RAW[f"{fam}:{edge}"] = z[k]
missing = [s for s in META if s not in RAW]
assert not missing, missing

# ------------------------------------------------------------------ string map
B2U = {}
_bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
_cs = _bs[:]
_n = 0
for b in range(256):
    if b not in _bs:
        _bs.append(b); _cs.append(256 + _n); _n += 1
U2B = {chr(c): b for b, c in zip(_bs, _cs)}
TOKF = {"G12": "gemma12", "O21": "o21", "L70": "l70", "A9": "a9"}
VMAX = {"G12": 262144, "O21": 201088, "L70": 128256, "A9": 131072}


def norm_strings(fam):
    tk = Tokenizer.from_file(f"{P}/data/tokenizer_{TOKF[fam]}.json")
    added = set(tk.get_added_tokens_decoder())
    out, dup = {}, set()
    for i in range(min(tk.get_vocab_size(), VMAX[fam])):
        if i in added:
            continue
        t = tk.id_to_token(i)
        if t is None:
            continue
        if fam == "G12":
            if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", t):
                continue
            s = t.replace("\u2581", " ")
        else:
            try:
                s = bytes(U2B[c] for c in t).decode("utf-8")
            except (KeyError, UnicodeDecodeError):
                continue
        core = s[1:] if s.startswith(" ") else s
        if not core or core != core.strip():
            continue
        if not ((core.isalpha() and len(core) >= 4) or all(ord(c) > 127 for c in core)):
            continue
        if s in out:
            dup.add(s)
        out[s] = i
    for s in dup:
        del out[s]
    return out


SM = {f: norm_strings(f) for f in TOKF}
COMMON = sorted(set.intersection(*[set(v) for v in SM.values()]))
IDX = {f: np.array([SM[f][s] for s in COMMON]) for f in TOKF}
IDX["G31"] = IDX["G12"]
print("common strings", len(COMMON), {f: len(v) for f, v in SM.items()}, flush=True)

NAMES = sorted(RAW)
def intensity(x):
    x = x.astype(np.float64)
    return np.log1p(x) if INT == "nch" else np.log1p(x / np.median(x[x > 0]))


A = np.stack([intensity(RAW[s][IDX[META[s]["family"]]]) for s in NAMES])
ABAR = A.mean(0)
X1 = np.stack([ABAR, np.ones_like(ABAR)], 1)
Z = {}
for s, a in zip(NAMES, A):
    r = a - X1 @ np.linalg.lstsq(X1, a, rcond=None)[0]
    Z[s] = r / r.std()
DEC = np.searchsorted(np.quantile(ABAR, np.linspace(0, 1, 11)[1:-1]), ABAR)  # abar deciles

# ------------------------------------------------------------------ dictionary and tests
G12_LATER = [s for s in META if META[s]["family"] == "G12" and META[s]["streams"][0][0] == "UNLISTED"]
G31_LATER = [s for s in META if META[s]["family"] == "G31" and META[s]["streams"][0][0] == "UNLISTED"]
DICT = {
    "IF": ["G12:c6777c>5ba3ff", "G12:7bb2db>e1242b", "G12:c6777c>378bfb", "G12:7bb2db>d0f25b",
           "O21:9e85d3>d13727", "L70:base>9a2b75"],
    "reasoning": ["G12:c6777c>81ae97", "G12:7bb2db>fa705e", "G12:c6777c>a39835", "G12:7bb2db>b38a45",
                  "L70:fb32c4>fe289b"],
    "math": ["O21:base>9e85d3", "L70:9a2b75>fb32c4"],
    "agentic": G12_LATER + G31_LATER,
}
MIXES = ["G12:1332fa>c6777c", "G12:1332fa>7bb2db", "G31:f1321c>fc7a68", "G31:f1321c>13b7fe", "G31:f1321c>f1a05b",
         "A9:de732c>9bce30", "A9:9bce30>7bfc48", "A9:7bfc48>627607"]
ANOM = "O21:d13727>5ea7dc"
SINGLES = [s for c in CAPS for s in DICT[c]]


def streams(s):
    return {(t, c) for t, c, _ in META[s]["streams"]}


def caps_of(s):
    return {c for _, c, _ in META[s]["streams"]}


# chain id for unlisted tool-call stages: the stage's stream identity is unknown, so a whole later chain
# (restart + continuation) is treated as one stream
CHAIN = {}
for s in G12_LATER + G31_LATER:
    fam, e = s.split(":"); p, c = e.split(">")
    CHAIN[s] = (fam, c)
for _ in range(3):
    for s in CHAIN:
        fam, e = s.split(":"); p, c = e.split(">")
        for s2 in CHAIN:
            if s2.split(":")[1].split(">")[1] == p and s2.split(":")[0] == fam:
                CHAIN[s] = CHAIN[s2]


def excluded(target, d, mode):
    if d == target:
        return True
    if mode == "loso":
        return False
    if d in CHAIN and target in CHAIN and CHAIN[d] == CHAIN[target]:
        return True
    st_t = {x for x in streams(target) if x[0] != "UNLISTED"}
    return bool(st_t & {x for x in streams(d) if x[0] != "UNLISTED"})


def refs(target, mode):
    R = {}
    for c in CAPS:
        ds = [d for d in DICT[c] if not excluded(target, d, mode)]
        R[c] = (np.mean([Z[d] for d in ds], 0), ds)
    return R


def truth_share(s):
    tot = {}
    for _, c, m in META[s]["streams"]:
        tot[c] = tot.get(c, 0) + (m if m is not None else 1.0)
    T = sum(tot.values())
    return {c: tot.get(c, 0) / T for c in CAPS}


def fit(target, mode):
    R = refs(target, mode)
    M = np.stack([R[c][0] for c in CAPS] + [np.ones_like(ABAR), -np.ones_like(ABAR)], 1)
    w, _ = nnls(M, Z[target])
    pred = M @ w
    y = Z[target]
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    sh = w[:4] / w[:4].sum() if w[:4].sum() > 0 else np.zeros(4)
    return dict(zip(CAPS, sh)), r2, w[:4], {c: len(R[c][1]) for c in CAPS}


def kind(s):
    return "mixture" if s in MIXES else ("anomaly" if s == ANOM else "single")


# ------------------------------------------------------------------ M1
rows = []
M1 = {}
for s in MIXES + [ANOM] + SINGLES:
    for mode in ("loso", "lostream"):
        sh, r2, w, nref = fit(s, mode)
        tr = truth_share(s)
        M1[(s, mode)] = (sh, r2)
        own = max(tr, key=tr.get)
        rows.append({"stage": s, "kind": kind(s), "label": META[s]["label"], "mode": mode,
                     **{f"share_{c}": round(sh[c], 4) for c in CAPS},
                     **{f"true_{c}": round(tr[c], 4) for c in CAPS},
                     "R2": round(r2, 4), "L1_err": round(sum(abs(sh[c] - tr[c]) for c in CAPS), 4),
                     "own_cap": own if kind(s) != "mixture" else "",
                     "own_share_ge_0.7": int(sh[own] >= 0.7) if kind(s) != "mixture" else "",
                     "argmax_correct": int(max(sh, key=sh.get) == own) if kind(s) != "mixture" else "",
                     "n_refs": "/".join(str(nref[c]) for c in CAPS),
                     "w_raw": "/".join(f"{x:.3f}" for x in w)})
with open(f"{OUT}/shares{SUF}.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader(); wr.writerows(rows)

if INT != "nch":
    sys.exit(0)

# null for mixture L1 error: the L1 error a one-hot (single-capability) answer would get on a 4-way equal mix = 1.5;
# a random Dirichlet(1) share vector gets:
dl = rng.dirichlet(np.ones(4), 10000)
NULL_L1 = float(np.abs(dl - 0.25).sum(1).mean())

# ------------------------------------------------------------------ M2 presence
pct_cache = {s: (np.argsort(np.argsort(Z[s])) + 0.5) / len(ABAR) for s in Z}
dec_rows = [np.flatnonzero(DEC == d) for d in range(10)]


def enrich(sig_rows, target, nnull=200):
    p = pct_cache[target]
    E = p[sig_rows].mean()
    cnt = np.bincount(DEC[sig_rows], minlength=10)
    nulls = np.empty(nnull)
    for j in range(nnull):
        idx = np.concatenate([rng.choice(dec_rows[d], cnt[d], replace=False) for d in range(10) if cnt[d]])
        nulls[j] = p[idx].mean()
    return E, nulls.mean(), nulls.std(), (E - nulls.mean()) / nulls.std()


prow = []
for s in MIXES + [ANOM] + SINGLES:
    R = refs(s, "lostream")
    for c in CAPS:
        others = np.mean([R[o][0] for o in CAPS if o != c], 0)
        for sigmode, sig in (("contrast", R[c][0] - others), ("raw", R[c][0])):
            for k in (200, 1000, 5000):
                rows_k = np.argsort(-sig)[:k]
                E, nm, nsd, zz = enrich(rows_k, s, nnull=100 if k != 1000 else 200)
                prow.append({"stage": s, "kind": kind(s), "label": META[s]["label"], "cap": c, "sig": sigmode, "k": k,
                             "present_true": int(c in caps_of(s)), "E": round(E, 4), "null_mean": round(nm, 4),
                             "null_sd": round(nsd, 5), "z": round(zz, 2), "n_ref_stages": len(R[c][1])})
with open(f"{OUT}/presence.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(prow[0]))
    wr.writeheader(); wr.writerows(prow)


def auc_block(sel):
    y = np.array([r["present_true"] for r in sel]); x = np.array([r["z"] for r in sel])
    if y.min() == y.max():
        return None
    a = roc_auc_score(y, x)
    perm = [roc_auc_score(rng.permutation(y), x) for _ in range(2000)]
    return {"auc": round(a, 3), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
            "perm_p": round(float(np.mean(np.array(perm) >= a)), 4),
            "pos_z_gt3": f"{int(((x > 3) & (y == 1)).sum())}/{int(y.sum())}",
            "neg_z_gt3": f"{int(((x > 3) & (y == 0)).sum())}/{int((1 - y).sum())}"}


M2 = {}
for sigmode in ("contrast", "raw"):
    for k in (200, 1000, 5000):
        base_sel = [r for r in prow if r["sig"] == sigmode and r["k"] == k]
        M2[f"{sigmode}_k{k}"] = {
            "all": auc_block([r for r in base_sel if r["kind"] != "anomaly"]),
            "exact": auc_block([r for r in base_sel if r["kind"] != "anomaly" and r["label"] == "exact"]),
            "inferred": auc_block([r for r in base_sel if r["kind"] != "anomaly" and r["label"] == "inferred"]),
            "mixture_pos_vs_single_neg": auc_block([r for r in base_sel if (r["kind"] == "mixture" and r["present_true"]) or (r["kind"] == "single" and not r["present_true"])]),
        }

# ------------------------------------------------------------------ M3 (a) and (c); (b) from effrank.json
MIXCAPS = MIXES  # all carry all four capabilities
try:
    ER = json.load(open(f"{OUT}/effrank.json"))
except FileNotFoundError:
    ER = {}
trows = []
for s in MIXES:
    sh, r2 = M1[(s, "loso")]
    fam = META[s]["family"]
    others = [o for o in MIXES if META[o]["family"] != fam]
    cors = {o: float(np.corrcoef(Z[s], Z[o])[0, 1]) for o in others}
    teachers = {t for t, _, _ in META[s]["streams"]}
    er = ER.get(s, [])
    trows.append({"stage": s, "label": META[s]["label"], "n_teachers_true": len(teachers),
                  "a_resid_1mR2": round(1 - r2, 4),
                  "b_erank_mean": round(float(np.mean([r["erank"] for r in er])), 1) if er else "",
                  "b_stable_rank_mean": round(float(np.mean([r["stable_rank"] for r in er])), 2) if er else "",
                  "b_rel_step_mean": round(float(np.mean([r["rel_step"] for r in er])), 5) if er else "",
                  "b_n_mats": len(er),
                  "c_maxcorr_other_family_mix": round(max(cors.values()), 4),
                  "c_argmax": max(cors, key=cors.get)})


def sep(feature, sign):
    v = [(r[feature], r["n_teachers_true"]) for r in trows if r[feature] != ""]
    if len(v) < len(trows):
        return None
    x = np.array([a for a, _ in v], float) * sign; y = np.array([b == 2 for _, b in v], int)
    a = roc_auc_score(y, x)
    # exact permutation p over all C(8,2)=28 assignments of the two 2-teacher labels
    allauc = []
    for comb in combinations(range(len(y)), 2):
        yy = np.zeros(len(y), int); yy[list(comb)] = 1
        allauc.append(roc_auc_score(yy, x))
    return {"auc_2teach_higher": round(a, 3), "exact_perm_p": round(float(np.mean(np.array(allauc) >= a - 1e-12)), 4)}


M3 = {f: {"higher_for_2_teachers": sep(f, +1)} for f in
      ["a_resid_1mR2", "b_erank_mean", "b_stable_rank_mean", "c_maxcorr_other_family_mix"]}
M3["c_maxcorr_other_family_mix"]["lower_for_2_teachers"] = sep("c_maxcorr_other_family_mix", -1)

# ------------------------------------------------------------------ M5 anomaly decode (O21 full vocab)
tko = Tokenizer.from_file(f"{P}/data/tokenizer_o21.json")
O21S = [s for s in NAMES if s.startswith("O21:")]
Afull = {s: np.log1p(RAW[s].astype(np.float64)) for s in O21S}
abo = np.mean(list(Afull.values()), 0)
Xo = np.stack([abo, np.ones_like(abo)], 1)
zo = Afull[ANOM] - Xo @ np.linalg.lstsq(Xo, Afull[ANOM], rcond=None)[0]
top_full = [(int(i), tko.decode([int(i)]), round(float(zo[i]), 2)) for i in np.argsort(-zo)[:60]]
# capability class of the anomaly's top common-space rows: argmax over capabilities of contrast-signature percentile
R = refs(ANOM, "lostream")
contr = {c: R[c][0] - np.mean([R[o][0] for o in CAPS if o != c], 0) for c in CAPS}
cpct = {c: (np.argsort(np.argsort(contr[c])) + 0.5) / len(ABAR) for c in CAPS}
M5cls = {}
for k in (100, 500, 2000):
    top = np.argsort(-Z[ANOM])[:k]
    cls = [max(CAPS, key=lambda c: cpct[c][t]) for t in top]
    M5cls[k] = {c: cls.count(c) for c in CAPS}
# same class counts for the single-stream controls (what a single stream looks like)
M5ctrl = {}
for s in SINGLES:
    Rs = refs(s, "lostream")
    cs = {c: Rs[c][0] - np.mean([Rs[o][0] for o in CAPS if o != c], 0) for c in CAPS}
    cp = {c: (np.argsort(np.argsort(cs[c])) + 0.5) / len(ABAR) for c in CAPS}
    top = np.argsort(-Z[s])[:500]
    cls = [max(CAPS, key=lambda c: cp[c][t]) for t in top]
    M5ctrl[s] = {c: cls.count(c) for c in CAPS}
top_common = [(COMMON[i], round(float(Z[ANOM][i]), 2), max(CAPS, key=lambda c: cpct[c][i])) for i in np.argsort(-Z[ANOM])[:60]]

json.dump({"n_common_strings": len(COMMON), "null_L1_dirichlet": NULL_L1, "M2_auc": M2, "M3": M3, "M3_rows": trows,
           "M5": {"class_counts_topk": M5cls, "class_counts_single_controls_top500": M5ctrl,
                  "top_rows_o21_full": top_full, "top_rows_common": top_common},
           "dict": DICT}, open(f"{OUT}/mixlab_summary.json", "w"), indent=1, default=str)
with open(f"{OUT}/teachers.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(trows[0]))
    wr.writeheader(); wr.writerows(trows)
print("done")
