"""Which prompt types make a checkpoint switch teacher style?  Probe prompts span 20 task types.

Classifier: teacher text on the 240 main prompts plus the probe prompts (with and without reasoning),
plus the family base's own samples.  Output: per prompt source, the argmax-class counts of the
checkpoint's samples.  usage: probe_cls.py BASE STUDENT...
"""
import glob
import json
import sys
from collections import Counter

import numpy as np

import classify as C


def probe_teacher_rows(chars):
    rows = []
    for f in sorted(glob.glob(f"{C.P}/agents/FuncGrad/data/teacher_probe/*.json")):
        j = json.load(open(f))
        r, c, t = j.get("reasoning") or "", j.get("content") or "", C.TEACHERS.index(j["teacher"])
        rows.append((C.render(r, c)[:chars], t))
        if r.strip() and c.strip():
            rows.append((C.render("", c)[:chars], t))
    return rows


def main():
    base, students = sys.argv[1], sys.argv[2:]
    chars = 1200
    T = [(t[0], t[1]) for t in C.teacher_rows(chars)] + probe_teacher_rows(chars)
    B = C.gen_rows(base, chars, "") + C.gen_rows(base, chars, "_probe")
    X = np.array([t[0] for t in T] + [b[0] for b in B], dtype=object)
    y = np.array([t[1] for t in T] + [8] * len(B))
    clf = C.make().fit(X, y)
    names = C.TEACHERS + ["base"]
    for s in students:
        S = C.gen_rows(s, chars, "_probe")
        pr = clf.predict_proba(np.array([r[0] for r in S], dtype=object))
        src = np.array([r[1].split("-")[1] for r in S])
        print(f"== {s}: all probes mean " + " ".join(f"{names[i]}{100 * v:.0f}" for i, v in sorted(enumerate(pr.mean(0)), key=lambda z: -z[1])[:5]))
        for u in sorted(set(src)):
            m = pr[src == u].mean(0)
            am = Counter(names[i] for i in pr[src == u].argmax(1))
            print(f"   {u:42} n={int((src == u).sum())} mean: " + " ".join(f"{names[i]}{100 * m[i]:.0f}" for i in np.argsort(-m)[:3]) + f" | argmax {dict(am.most_common(3))}")


if __name__ == "__main__":
    main()
