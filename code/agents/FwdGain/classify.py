"""Which teacher does a checkpoint's own output look like?  9-way text classifier: 8 teachers + the family base.

Training text: teacher completions sampled from the APIs (with reasoning, and answer-only), plus the
base checkpoint's own samples.  Test text: each student's own samples on the same prompts.
A discriminative classifier ignores what all teachers share, so its confusion matrix is near-diagonal
(unlike likelihood gains, which are dominated by a component shared by every distilled student).
Every text is first reduced to (reasoning, answer) and re-rendered the same way for all families.
Copy of agents/FuncGrad/classify.py for FwdGain: reads gen files from results/FwdGain/clsres, writes
results/FwdGain/style_<base>.json, never opens an answer key.
usage: classify.py BASE STUDENT... [--tags "" _force] [--chars 1200]
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline, make_union

P = "/home/ubuntu/studies/weight-genealogy-20261205"
RES = f"{P}/results/FwdGain/clsres"  # links to results/FuncGrad/gen_*.json plus results/FwdGain/gen_*.json
OUTDIR = f"{P}/results/FwdGain"
CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
# "llama31": samples of the public Llama-3.1-70B-Instruct, a stand-in for the unscored teacher llama405
CLASSES = TEACHERS + ["base", "llama31"]


PLAIN = False  # Llama-class students have no reasoning channel: reasoning and answer are one plain text


def render(r, c):
    r, c = r.strip(), c.strip()
    if PLAIN:
        return (r + "\n\n" + c).strip()
    return (f"<think>\n{r}\n</think>\n" if r else "") + c


def split(text):
    """Raw decoded sample -> (reasoning, answer) for Gemma thought, gpt-oss harmony and Apertus inner channels."""
    m = re.match(r"\s*(?:<\|channel>thought\n?)+(.*?)(?:<channel\|>(.*)|$)", text, re.S)
    if m:
        return m.group(1), m.group(2) or ""
    m = re.match(r"\s*<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>(.*)|$)", text, re.S)
    if m:
        rest = re.sub(r"<\|start\|>assistant|<\|channel\|>(final|commentary)[^<]*|<\|message\|>|<\|constrain\|>", " ", m.group(2) or "")
        return m.group(1), rest
    m = re.match(r"\s*<\|inner_prefix\|>(.*?)(?:<\|inner_suffix\|>(.*)|$)", text, re.S)
    if m:
        return m.group(1), m.group(2) or ""
    m = re.match(r"\s*<think>(.*?)(?:</think>(.*)|$)", text, re.S)
    if m:
        return m.group(1), m.group(2) or ""
    return "", re.sub(r"<\|channel\|>final<\|message\|>", "", text)


def teacher_rows(chars):
    """(text, class, prompt id, capability, has_reasoning).  Reasoning teachers also get an answer-only row."""
    rows = []
    for f in sorted(glob.glob(f"{P}/agents/FuncGrad/data/teacher_out/*.json")):
        j = json.load(open(f))
        r, c, t = j.get("reasoning") or "", j.get("content") or "", TEACHERS.index(j["teacher"])
        rows.append((render(r, c)[:chars], t, j["id"], j["cap"], bool(r.strip())))
        if r.strip() and c.strip():
            rows.append((render("", c)[:chars], t, j["id"], j["cap"], False))
    return rows


def gen_rows(model, chars, tag=""):
    return [(render(*split(o["text"]))[:chars], o["id"], o["cap"]) for o in json.load(open(f"{RES}/gen_{model}{tag}.json"))]


def make():
    return make_pipeline(
        make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200000),
                   TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False)),
        LogisticRegression(C=20, max_iter=300))


def top(v, k=3):
    return " ".join(f"{CLASSES[i]}{100 * v[i]:.0f}" for i in np.argsort(-v)[:k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("students", nargs="*")
    ap.add_argument("--tags", nargs="*", default=[""])
    ap.add_argument("--chars", type=int, default=1200)
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--plain", action="store_true", help="render reasoning and answer as one plain text (no-channel families)")
    a = ap.parse_args()
    global PLAIN
    PLAIN = a.plain
    T = teacher_rows(a.chars)
    B = [r for tag in ("", "_force") if os.path.exists(f"{RES}/gen_{a.base}{tag}.json") for r in gen_rows(a.base, a.chars, tag)]
    L = gen_rows("llama31_70b", a.chars) if a.base != "llama31_70b" and os.path.exists(f"{RES}/gen_llama31_70b.json") else []
    X = np.array([t[0] for t in T] + [b[0] for b in B] + [r[0] for r in L], dtype=object)
    y = np.array([t[1] for t in T] + [len(TEACHERS)] * len(B) + [len(TEACHERS) + 1] * len(L))
    g = np.array([t[2] for t in T] + [b[1] for b in B] + [r[1] for r in L])
    if a.cv:
        has_r = np.array([t[4] for t in T] + [("<think>" in b[0]) for b in B] + [False] * len(L))
        cv = np.zeros((len(y), len(CLASSES)))
        for tr, te in GroupKFold(3).split(X, y, g):
            m = make().fit(X[tr], y[tr])
            cv[np.ix_(te, m.classes_)] = m.predict_proba(X[te])
        ok = cv.argmax(1) == y
        print(f"held-out prompts: accuracy {ok.mean():.3f} | with reasoning {ok[has_r].mean():.3f} | answer-only {ok[~has_r].mean():.3f} | base recall {ok[y == 8].mean():.3f}")
        print("recall by class: " + " ".join(f"{c}{100 * ok[y == i].mean():.0f}" for i, c in enumerate(CLASSES)))
    clf = make().fit(X, y)
    out_path = f"{OUTDIR}/style_{a.base}.json"
    result = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for s in a.students:
        key = None  # FwdGain copy: answer keys are not read
        for tag in a.tags:
            if not os.path.exists(f"{RES}/gen_{s}{tag}.json"):
                continue
            S = gen_rows(s, a.chars, tag)
            pr = np.zeros((len(S), len(CLASSES)))
            pr[:, clf.classes_] = clf.predict_proba(np.array([r[0] for r in S], dtype=object))
            caps = np.array([r[2] for r in S])
            think = np.array(["<think>" in r[0] for r in S])
            cells = []
            res = {"reasons_in": float(think.mean())}
            for c in CAPS:
                m = pr[caps == c].mean(0)
                res[c] = dict(zip(CLASSES, map(float, m)))
                truth = ""
                if key:
                    truth = " [key " + (",".join(f"{t}:{v:g}" for t, v in key[c].items() if v > 0) or "none") + "]"
                cells.append(f"{c[:4]}: {top(m)}{truth}")
            res["all"] = dict(zip(CLASSES, map(float, pr.mean(0))))
            result.setdefault(s, {})[tag or "default"] = res
            print(f"{s}{tag or '':7} think{100 * think.mean():3.0f}% | " + " | ".join(cells), flush=True)
    json.dump(result, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main()
