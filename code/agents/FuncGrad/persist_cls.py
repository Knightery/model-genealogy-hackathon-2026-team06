"""Score the mode-elicitation test: after a teacher-written opening, whose style does the continuation have?

8-way classifier trained on the middle of teacher texts (openings removed, since the opening is forced).
For each capability and opening teacher t: P(continuation classified as t) for the student minus the same
for the family base (the base measures plain in-context imitation).
usage: persist_cls.py BASE STUDENT... [--k 12]
"""
import argparse
import glob
import json

import numpy as np

from classify import CAPS, P, RES, TEACHERS, make

SKIP, LEN = 60, 800


def mid(r, c):
    return f"<think>\n{r[SKIP:SKIP + LEN]}" if r.strip() else c[SKIP : SKIP + LEN]


def cont(o):
    t = o["text"]
    if o["thought"]:
        return "<think>\n" + t.split("<channel|>")[0][:LEN]
    return t[:LEN]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("students", nargs="+")
    ap.add_argument("--k", type=int, default=12)
    a = ap.parse_args()
    X, y = [], []
    for f in sorted(glob.glob(f"{P}/agents/FuncGrad/data/teacher_out/*.json")):
        j = json.load(open(f))
        r, c = j.get("reasoning") or "", j.get("content") or ""
        if len(r.strip() or c.strip()) > SKIP + 100:
            X.append(mid(r, c))
            y.append(TEACHERS.index(j["teacher"]))
    clf = make().fit(np.array(X, dtype=object), np.array(y))

    def table(m):
        rows = json.load(open(f"{RES}/persist_{m}_k{a.k}.json"))
        pr = clf.predict_proba(np.array([cont(o) for o in rows], dtype=object))
        out = {}
        for cap in CAPS:
            for ti, t in enumerate(TEACHERS):
                sel = [i for i, o in enumerate(rows) if o["cap"] == cap and o["teacher"] == t]
                if sel:
                    out[(cap, t)] = pr[sel].mean(0)
        return out

    B = table(a.base)
    print("cells: P(continuation reads as the opening teacher), student minus base, in points; * marks key teachers")
    for s in a.students:
        S = table(s)
        kf = glob.glob(f"{P}/data/keys/{s}*.json")
        key = json.load(open(kf[0]))["token_ground_truth"] if kf else None
        print(f"\n{s}   {'cap':10}" + "".join(f"{t:>10}" for t in TEACHERS) + "   top / key")
        for cap in CAPS:
            cells, ex = [], {}
            for ti, t in enumerate(TEACHERS):
                if (cap, t) not in S or (cap, t) not in B:
                    cells.append(f"{'-':>10}")
                    continue
                ex[t] = 100 * (S[(cap, t)][ti] - B[(cap, t)][ti])
                star = "*" if key and key[cap].get(t, 0) > 0 else " "
                cells.append(f"{100 * S[(cap, t)][ti]:5.0f}{ex[t]:+4.0f}{star}")
            truth = (",".join(t for t, v in key[cap].items() if v > 0) or "none") if key else ""
            print(f"         {cap:10}" + "".join(cells) + f"   {max(ex, key=ex.get)} / {truth}")


if __name__ == "__main__":
    main()
