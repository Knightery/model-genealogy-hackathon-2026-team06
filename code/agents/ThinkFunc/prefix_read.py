#!/usr/bin/env python
"""Teacher-only, prompt-held-out classification of ONE checkpoint's forced continuations.
Remove its exact first 12 tokens from each teacher's training text; never score the supplied head.
Within each prompt/channel, compare class-t evidence under prefix t versus other prefixes.
Usage: prefix_read.py --students ID [--no-keys] [--csv output.csv] [--out output.json]
No answer key is opened. Each process uses only one student's samples.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import collections
import csv
import glob
import gzip
import hashlib
import itertools
import json
import re
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

threadpool_limits(1)
warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices are expected for absent cells

P = "/home/ubuntu/studies/weight-genealogy-20261205"
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]  # T=8, llama405 unscored
REASONERS = ["large", "beam", "inkling", "muse", "ergo", "nemotron"]
ANSWER_ONLY = ["maverick", "large3"]
CAPS = ["reasoning", "math", "IF", "agentic"]
TOKENIZER = dict(G12="gemma12", G31="gemma12", O21="o21", A9="a9", L70="l70")  # family -> data/tokenizer_<x>.json
PERSIST_DIRS = ["results/FuncGrad", "results/IsoProbe"]  # first hit wins
K_TOK, LEN, MINLEN, FOLDS, B, NPERM, SEED = 12, 800, 40, 5, 2000, 2000, 0
PRIMARY = dict(panel="R6", score="dc_logodds")
# any chat-template marker ends the channel the prefix was forced into (Gemma, harmony, Llama, <think> layouts)
MARK = re.compile(r"<channel\|>|<\|channel>|<\|channel\|>|<\|end\|>|<\|start\|>|<\|message\|>|<\|return\|>|<\|call\|>|<turn\|>|<\|turn>"
                  r"|<end_of_turn>|<start_of_turn>|<\|eot_id\|>|<\|start_header_id\|>|<\|im_end\|>|<\|im_start\|>|</?think>|</s>")

ap = argparse.ArgumentParser()
ap.add_argument("--students", nargs=1, required=True, help="exactly one target checkpoint")
ap.add_argument("--no-keys", action="store_true", default=True, help="always key-free")
ap.add_argument("--out", default=None)
ap.add_argument("--csv", default=None, help="write R6 features keyed by student,cap,teacher")
ap.add_argument("--predictions", default=None, help="write raw held-out R6 class probabilities per continuation (jsonl.gz, no keys)")
args = ap.parse_args()
sid,=args.students
if not re.fullmatch(r'[0-9a-f]{6}',sid):ap.error('six-hex student ID required')
if args.out is None:args.out=f'{P}/agents/ThinkFunc/strict_prefix_{sid}.json'


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def num(x, nd=4):
    x = float(x)
    return round(x, nd) if np.isfinite(x) else None


def make():
    return make_pipeline(
        make_union(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True, max_features=60000),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False, max_features=60000),
        ),
        LogisticRegression(C=10, max_iter=500, class_weight="balanced"),
    )


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def continuation(o):
    """Checkpoint text after the forced prefix, up to the first template marker of any layout."""
    return MARK.split(o["text"], maxsplit=1)[0][:LEN]


# ---------------------------------------------------------------- data
own_meta=f'{P}/results/IsoProbe/meta_{sid}.json'
if os.path.exists(own_meta):fam=json.load(open(own_meta))['family']
elif sid in ('378bfb','d0f25b','1332fa'):fam='G12'  # existing G12-only FuncGrad prefix protocol
else:raise ValueError(f'No tokenizer protocol for target {sid}')
family={sid:fam}
corpus=[r for line in open(f'{P}/results/GLMPOC/corpus_raw.jsonl') if (r:=json.loads(line))['kind']=='teacher' or (r['kind']=='student' and r['source']==sid)]
teach = {(r["source"], r["prompt_id"]): r for r in corpus if r["kind"] == "teacher" and r["source"] in TEACHERS}
persist_files = {}
for d in PERSIST_DIRS:
    for s in args.students:
        f = f"{P}/{d}/persist_{s}_k{K_TOK}.json"
        if s not in persist_files and os.path.exists(f):
            persist_files[s] = f
persist = {s: json.load(open(f)) for s, f in persist_files.items()}
STUDENTS = sorted(persist)
# the forcing scripts open the thought channel with Gemma's literal "<|channel>thought\n" in every family
XTEMPLATE = {s: family[s] not in ("G12", "G31") and any(o["thought"] for o in persist[s]) for s in STUDENTS}
default = {s: {r["prompt_id"]: r for r in corpus if r["kind"] == "student" and r["source"] == s} for s in persist}
prompts = sorted({pid for _, pid in teach}, key=lambda x: (x.split("-")[0], x))
cap_of = {r["prompt_id"]: r["cap"] for r in teach.values()}
fold = {}
for c in CAPS:
    for i, pid in enumerate([p for p in prompts if cap_of[p] == c]):
        fold[pid] = i % FOLDS
CLASSES = {"R6": REASONERS, "A8ans": TEACHERS, "ALL8": TEACHERS}
ROWS = {"R6": REASONERS, "A8ans": ANSWER_ONLY, "ALL8": TEACHERS}  # prefix teachers compared within a panel
PANELS = list(CLASSES)


def in_panel(panel, o):
    return panel == "ALL8" or o["thought"] == (panel == "R6")


# ---------------------------------------------------------------- cross-fit scoring, one classifier set per tokenizer
prob = {pn: {} for pn in PANELS}      # (student, prompt, prefix teacher) -> class probabilities
prob_def = {pn: {} for pn in PANELS}  # (student, prompt) -> class probabilities of the default sample
cv, head_check, tok_files = {}, {}, {}
dropped = collections.Counter()
for tk in sorted({TOKENIZER[family[s]] for s in STUDENTS}):
    mine = [s for s in STUDENTS if TOKENIZER[family[s]] == tk]
    tok_files[tk] = f"{P}/data/tokenizer_{tk}.json"
    tok = Tokenizer.from_file(tok_files[tk])

    def after_prefix(text):
        """Text with its own first 12 tokens removed (None when it has fewer), capped at LEN characters."""
        text = text.strip()
        off = tok.encode(text, add_special_tokens=False).offsets
        return (text[: off[K_TOK - 1][1]], text[off[K_TOK - 1][1]:][:LEN]) if len(off) >= K_TOK else (text, None)

    for s in mine:  # check only: the forced prefix is the teacher text's own first 12 tokens under this tokenizer
        n_ok = 0
        for o in persist[s]:
            src = teach[(o["teacher"], o["id"])]
            n_ok += after_prefix(src["reasoning"].strip() or src["content"])[0] == o["head"]
        head_check[s] = dict(rows=len(persist[s]), head_equals_first_12_teacher_tokens=n_ok)
    docs = {"R6": [], "A8ans": []}
    for (t, pid), r in teach.items():
        if t in REASONERS and r["reasoning"].strip():
            x = after_prefix(r["reasoning"])[1]
            if x is not None and len(x.strip()) >= MINLEN:
                docs["R6"].append((x, t, pid))
        if r["content"].strip():
            x = after_prefix(r["content"])[1]
            if x is not None and len(x.strip()) >= MINLEN:
                docs["A8ans"].append((x, t, pid))
    docs["ALL8"] = docs["R6"] + docs["A8ans"]
    for pn, dd in docs.items():
        X = np.array([d[0] for d in dd], dtype=object)
        y = np.array([CLASSES[pn].index(d[1]) for d in dd])
        f = np.array([fold[d[2]] for d in dd])
        hit = np.zeros(len(y), bool)
        for k in range(FOLDS):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf = make().fit(X[f != k], y[f != k])
            hit[f == k] = clf.predict(X[f == k]) == y[f == k]
            keys, txt = [], []
            for s in mine:
                forced = set()
                for o in persist[s]:
                    if fold[o["id"]] != k or not in_panel(pn, o):
                        continue
                    forced.add(o["id"])
                    x = continuation(o)
                    if len(x.strip()) < MINLEN:
                        dropped[(pn, s, o["cap"], o["teacher"])] += 1
                        continue
                    keys.append((prob[pn], (s, o["id"], o["teacher"])))
                    txt.append(x)
                if pn != "R6":  # unforced samples of the same checkpoint, answer view
                    for pid in sorted(forced & set(default[s])):
                        r = default[s][pid]
                        x = after_prefix(r["content"])[1]
                        if x is not None and len(x.strip()) >= MINLEN:
                            keys.append((prob_def[pn], (s, pid)))
                            txt.append(x)
            if txt:
                for (store, key_), p in zip(keys, clf.predict_proba(np.array(txt, dtype=object))):
                    store[key_] = p
        cv[f"{tk}/{pn}"] = dict(n_docs=len(y), n_classes=len(CLASSES[pn]), chance=round(1 / len(CLASSES[pn]), 4),
                                heldout_prompt_accuracy=round(float(hit.mean()), 4),
                                recall={t: round(float(hit[y == i].mean()), 4) for i, t in enumerate(CLASSES[pn])})
        print(tk, pn, cv[f"{tk}/{pn}"], flush=True)


if args.predictions:  # raw held-out evidence for recounts: one line per scored thought-channel continuation
    with gzip.GzipFile(args.predictions, "wb", mtime=0) as fh:
        for (s, pid, t), p in sorted(prob["R6"].items()):
            fh.write((json.dumps(dict(student=s, prompt_id=pid, cap=cap_of[pid], prefix_teacher=t,
                                      prob={c: float(x) for c, x in zip(REASONERS, p)})) + "\n").encode())


# ---------------------------------------------------------------- cell statistics
def diag_gain(X):
    """X[p, a, b] (NaN = missing row) -> d[p, a] = X[p,a,a] - mean over other available prefixes a' of X[p,a',a]."""
    Pn, K, _ = X.shape
    d = np.full((Pn, K), np.nan)
    for a in range(K):
        d[:, a] = X[:, a, a] - np.nanmean(np.delete(X[:, :, a], a, axis=1), axis=1)
    return d


def contrasts(G):
    """G[..., cap, teacher] -> raw cap contrast and double-centred cap x teacher contrast (absent cells skipped)."""
    n = (~np.isnan(G)).sum(-2, keepdims=True)
    col = np.nanmean(G, -2, keepdims=True)
    cc = (G - col) * n / np.maximum(n - 1, 1)
    dc = G - col - np.nanmean(G, -1, keepdims=True) + np.nanmean(G, (-2, -1), keepdims=True)
    return np.where(n > 1, cc, np.nan), np.where(n > 1, dc, np.nan)


def ranks(M):
    """Rank within each capability row, 1 = highest; absent cells rank last."""
    return np.where(np.isnan(M), -np.inf, M).__neg__().argsort(-1, kind="stable").argsort(-1, kind="stable") + 1


rng = np.random.default_rng(SEED)
cells, per_prompt, tables, boot, dstore = [], [], {}, {}, {}
for pn in PANELS:
    rows_t, cls = ROWS[pn], CLASSES[pn]
    col = [cls.index(t) for t in rows_t]
    for s in STUDENTS:
        rws = persist[s]
        pids = {c: sorted({o["id"] for o in rws if o["cap"] == c}) for c in CAPS}
        n_raw = collections.Counter((o["cap"], o["teacher"]) for o in rws if in_panel(pn, o))
        res = {}
        for scale in ("logodds", "prob"):
            G, Gb, Gp, same, other, npair = [], [], [], [], [], []
            for c in CAPS:
                X = np.full((len(pids[c]), len(rows_t), len(rows_t)), np.nan)
                for i, pid in enumerate(pids[c]):
                    for a, t in enumerate(rows_t):
                        p = prob[pn].get((s, pid, t))
                        if p is not None:
                            X[i, a] = (logit(p) if scale == "logodds" else p)[col]
                d = diag_gain(X)
                dg = np.einsum("paa->pa", X)
                G.append(np.nanmean(d, 0))
                idx = rng.integers(0, len(d), (B, len(d)))
                Gb.append(np.nanmean(d[idx], 1))
                perm = np.empty((NPERM, len(rows_t)))
                for b in range(NPERM):  # shuffle prefix labels within each prompt among available rows
                    Xp = X.copy()
                    for i in range(len(X)):
                        av = np.flatnonzero(~np.isnan(X[i, :, 0]))
                        Xp[i, av] = X[i, rng.permutation(av)]
                    perm[b] = np.nanmean(diag_gain(Xp), 0)
                Gp.append(perm)
                same.append(np.nanmean(np.where(np.isnan(d), np.nan, dg), 0))
                other.append(np.nanmean(dg - d, 0))
                npair.append((~np.isnan(d)).sum(0))
                if scale == "logodds":
                    dstore[(pn, s, c)] = (pids[c], d)
                    if pn != "ALL8":
                        per_prompt += [[s, pn, c, pid, t, num(dg[i, a], 3), num(dg[i, a] - d[i, a], 3), num(d[i, a], 3)]
                                       for i, pid in enumerate(pids[c]) for a, t in enumerate(rows_t) if not np.isnan(d[i, a])]
            G, Gb, Gp = np.array(G), np.stack(Gb, 1), np.stack(Gp, 1)  # [cap, t], [B, cap, t], [NPERM, cap, t]
            cc, dc = contrasts(G)
            ccb, dcb = contrasts(Gb)
            ccp, dcp = contrasts(Gp)
            res[scale] = dict(G=G, cc=cc, dc=dc, Gb=Gb, ccb=ccb, dcb=dcb, Gp=Gp, ccp=ccp, dcp=dcp,
                              same=np.array(same), other=np.array(other), npair=np.array(npair))
        top = {(pid, t): cls[int(p.argmax())] for (ss, pid, t), p in prob[pn].items() if ss == s}
        tables[(pn, s)] = {f"{k}_{sc}": res[sc][k] for sc in res for k in ("G", "cc", "dc")}
        boot[(pn, s)] = {f"{k}_{sc}": res[sc][k + "b"] for sc in res for k in ("G", "cc", "dc")}
        rk = {k: ranks(v) for k, v in tables[(pn, s)].items()}
        for ci, c in enumerate(CAPS):
            for ti, t in enumerate(rows_t):
                t_same = [top[(pid, t)] == t for pid in pids[c] if (pid, t) in top]
                t_oth = [top[(pid, a)] == t for pid in pids[c] for a in rows_t if a != t and (pid, a) in top]
                rec = dict(student=s, family=family[s], cross_template=XTEMPLATE[s], panel=pn, cap=c, teacher=t, n_rows_raw=n_raw[(c, t)],
                           n_rows_dropped_short=dropped[(pn, s, c, t)], n_prompts_paired=int(res["logodds"]["npair"][ci, ti]),
                           top1_same_prefix=num(np.mean(t_same)) if t_same else None,
                           top1_other_prefix=num(np.mean(t_oth)) if t_oth else None)
                for sc in ("logodds", "prob"):
                    r = res[sc]
                    rec[f"same_{sc}"] = num(r["same"][ci, ti])
                    rec[f"other_{sc}"] = num(r["other"][ci, ti])
                    for k in ("G", "cc", "dc"):
                        v, bs, pm = r[k][ci, ti], r[k + "b"][:, ci, ti], r[k + "p"][:, ci, ti]
                        ok = np.isfinite(v)
                        rec[f"{k}_{sc}"] = num(v)
                        rec[f"{k}_{sc}_ci95"] = [num(q) for q in np.nanpercentile(bs, [2.5, 97.5])] if ok else None
                        rec[f"{k}_{sc}_perm_p"] = num((1 + (pm >= v).sum()) / (1 + NPERM)) if ok else None
                        rec[f"{k}_{sc}_rank"] = int(rk[f"{k}_{sc}"][ci, ti]) if ok else None
                if pn != "R6":  # within-checkpoint control: same prompt, no forced prefix (answer view)
                    dv = [logit(prob[pn][(s, pid, t)])[cls.index(t)] - logit(prob_def[pn][(s, pid)])[cls.index(t)]
                          for pid in pids[c] if (s, pid, t) in prob[pn] and (s, pid) in prob_def[pn]]
                    rec["gain_vs_default_logodds"] = num(np.mean(dv)) if dv else None
                    rec["gain_vs_default_n"] = len(dv)
                    rec["gain_vs_default_se"] = num(np.std(dv, ddof=1) / np.sqrt(len(dv))) if len(dv) > 1 else None
                    df = [prob_def[pn][(s, pid)][cls.index(t)] for pid in pids[c] if (s, pid) in prob_def[pn]]
                    rec["default_prob"] = num(np.mean(df)) if df else None
                cells.append(rec)

if args.csv:  # no-key feature export
    with open(args.csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["student", "family", "cap", "teacher", "G_logodds", "dc_logodds", "n_prompts_paired", "cross_template"])
        w.writerows([r["student"], r["family"], r["cap"], r["teacher"], r["G_logodds"], r["dc_logodds"], r["n_prompts_paired"], int(r["cross_template"])]
                    for r in cells if r["panel"] == "R6")

absent_rows = {s: {f"{c}:{t}": 20 - n for c in CAPS for t in TEACHERS
                   if (n := sum(o["cap"] == c and o["teacher"] == t for o in rows)) < 20} for s, rows in persist.items()}
out = dict(
    meta=dict(
        inputs={os.path.relpath(f, P): sha(f) for f in [f"{P}/results/GLMPOC/corpus_raw.jsonl"] + sorted(tok_files.values()) + [persist_files[s] for s in STUDENTS]},
        params=dict(k_tokens=K_TOK, len_chars=LEN, min_chars=MINLEN, folds=FOLDS, bootstrap=B, permutations=NPERM, seed=SEED,
                    classifier="tfidf char_wb 1-4 + word 1-2 (60k each), LogisticRegression C=10 balanced; teacher text only, own first 12 tokens (family tokenizer) removed, cross-fit by prompt"),
        teachers=TEACHERS, reasoners=REASONERS, answer_only=ANSWER_ONLY, caps=CAPS, students_scored=STUDENTS,
        family={s: family[s] for s in STUDENTS}, head_check=head_check, classifier_heldout=cv, primary=PRIMARY, keys_used=not args.no_keys,
        cross_template=dict(students=XTEMPLATE, note="True = thought prefixes were forced behind Gemma's literal '<|channel>thought\\n' inside a non-Gemma chat template; "
                            "R6 rows of such a checkpoint are text after a foreign tag, not its native reasoning channel, and are cut at the first marker of any template"),
        definitions=dict(G="mean over prompts of [score(class t | prefix t) - mean over other prefixes in the panel of score(class t | prefix a)]",
                         cc="G[cap,t] - mean of G[other caps,t]", dc="G[cap,t] - G[cap,.] - G[.,t] + G[.,.]",
                         logodds="log p/(1-p) of the cross-fit class probability", perm_p="one-sided, prefix labels shuffled within prompt",
                         ci95="percentile bootstrap over prompts within capability", rank="1 = highest among the panel's teachers in that capability",
                         gain_vs_default="log-odds(class t | prefix t) - log-odds(class t | same checkpoint's unforced sample, same prompt)",
                         per_prompt_columns=["student", "panel", "cap", "prompt", "prefix_teacher", "logodds_same_prefix", "mean_logodds_other_prefixes", "d"]),
    ),
    cells=cells,
    per_prompt=per_prompt,
    missing=dict(
        requested_without_forced_prefix_samples=[s for s in args.students if s not in persist],
        reason="no persist_<id>_k12.json under results/FuncGrad or results/IsoProbe; generating one needs a GPU forward run",
        forced_rows_absent=absent_rows,
        forced_rows_absent_reason="teacher text shorter than 32 tokens for that prompt, so no 12-token prefix was forced (20 prompts per capability were attempted)",
        continuations_dropped_shorter_than_MINLEN={"/".join(k): v for k, v in sorted(dropped.items())},
        llama405="not sampled and not scored (T=8)"),
)


json.dump(out, open(args.out, "w"), indent=None, separators=(",", ":"))

# ---------------------------------------------------------------- console summary
print("head check:", head_check)
for s in STUDENTS:
    print(f"\nR6 {s}  G_logodds / dc_logodds  n" + ("   (* key)" if not args.no_keys else ""))
    for c in CAPS:
        print(f"  {c:9}" + " ".join(f"{r['teacher'][:5]}{'*' if r.get('key') else ' '}{r['G_logodds']}/{r['dc_logodds']}/{r['n_prompts_paired']}"
                                     for r in cells if r["panel"] == "R6" and r["student"] == s and r["cap"] == c))
print("\nwrote", args.out, args.csv or "")
