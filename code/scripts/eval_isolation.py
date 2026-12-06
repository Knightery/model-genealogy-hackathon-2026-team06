#!/usr/bin/env python3
"""Offline scorer for single-checkpoint ("isolation") methods, plus the prior-only baselines they must beat.

usage: eval_isolation.py                     -> baselines
       eval_isolation.py SUBMISSION.json     -> public score (offline rule) and private score for that file
SUBMISSION.json is in the hackathon format: {student: {capability: {teacher: p | {"mean":..,"variance":..}}}}.
The private score uses results/Main/world_best.json, the answer key that scored 100.0 officially (to the
amount bin). Rule for the isolation award: fit on the 9 public students only and look at the private
number ONCE; a method tuned on it is tuned on the test set.
"""
import json, pathlib, sys
P = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P / "agents/Scorer")); sys.path.insert(0, str(P / "lib"))
import scoremodel as sm
import wg

CH = json.loads((P / "data/challenge.json").read_text())["students"]
TRUTH = {s: v["key"] for s, v in json.loads((P / "results/Main/world_best.json").read_text()).items()}
TEACHERS = lambda s: list(CH[s].get("possible_teachers") or CH[s].get("teachers"))
FAM = {}
for fam, F in wg.families().items():
    for m in list(F["members"]) + ([F["control"]] if F.get("control") else []):
        FAM["henryac/" + m] = fam
GROUP = lambda s: sm.FAMILY_GROUP[FAM[s]]
SPLIT = lambda s: CH[s]["split"]


def full(k):
    return {c: dict(k.get(c, {})) for c in sm.CAPS}


def score(sub, split):
    S = [s for s in CH if SPLIT(s) == split]
    L = {s: sm.student_loss(sub.get(s, {}), full(TRUTH[s]), TEACHERS(s)) for s in S}
    L0 = {s: sm.student_loss({}, full(TRUTH[s]), TEACHERS(s)) for s in S}
    return sm.split_score(L, L0, sm.weights(S, GROUP))


def prior(train, test, by_family, amounts):
    sub = {}
    for s in test:
        pool = [t for t in train if t != s and (not by_family or FAM[t] == FAM[s])] or [t for t in train if t != s]
        e = {c: {} for c in sm.CAPS}
        for c in sm.CAPS:
            for t in TEACHERS(s):
                ds = [TRUTH[p].get(c, {}).get(t, 0) for p in pool]
                pos = [d for d in ds if d > 0]
                if not pos:
                    continue
                p = len(pos) / len(ds)
                if amounts and p == 1.0:
                    m = sum(pos) / len(pos); e[c][t] = {"mean": m, "variance": max(1.0, sum((d - m) ** 2 for d in pos) / len(pos))}
                else:
                    e[c][t] = round(p, 4)
        sub[s] = e
    return sub


if __name__ == "__main__":
    pub = [s for s in CH if SPLIT(s) == "public"]; prv = [s for s in CH if SPLIT(s) == "private"]
    if len(sys.argv) > 1:
        sub = json.loads(pathlib.Path(sys.argv[1]).read_text())
        print(f"public (offline rule) {score(sub, 'public'):.2f}   private (offline rule, key that scored 100.0) {score(sub, 'private'):.2f}")
        sys.exit()
    print("students: public", len(pub), "private", len(prv), "| private by family:", {f: sum(FAM[s] == f for s in prv) for f in sorted(set(FAM.values()))})
    print("check: true keys score", round(score({s: {c: {t: {'mean': d, 'variance': 0} for t, d in TRUTH[s].get(c, {}).items()} for c in sm.CAPS} for s in CH}, 'private'), 2), "private; all-zero", round(score({}, 'private'), 2))
    print(f"{'baseline (fitted on public keys only)':62s} {'public, leave-one-out':>22s} {'private':>9s}")
    for name, byf, amt in (("one prior for every checkpoint (cell frequency in public keys)", False, False),
                           ("prior per architecture (cell frequency among public students of that architecture)", True, False),
                           ("same, with token amounts where every public student of the architecture agrees", True, True)):
        loo = prior(pub, pub, byf, amt); pr = prior(pub, prv, byf, amt)
        print(f"{name[:86]:86s} {score(loo, 'public'):8.2f} {score(pr, 'private'):9.2f}")
        json.dump(pr | prior(pub, pub, byf, amt), open(P / f"results/Main/iso_baseline_{'arch' if byf else 'global'}{'_amt' if amt else ''}.json", "w"))
