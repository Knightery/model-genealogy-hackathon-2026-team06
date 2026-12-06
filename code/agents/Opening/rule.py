"""Beam on mathematics from one student alone: the 'We need | solve' fork.

Feature: mean log P(' solve' | the student's reasoning channel starts 'We need') over the 25 mathematics prompts
where a teacher text supplies that opening (results/Opening/fork.json, from FwdGain's per-token files).
Rule: beam / math at Q if the feature is above the cut.  The cut is the midpoint between the lowest PUBLIC student
that has beam on mathematics in its key and the highest PUBLIC student that does not; if the public students do not
separate, there is no rule.  Families without a reasoning channel (Llama-70B) have no feature and are left alone.
usage: rule.py BASE.json [OUT.json] [--hedge]     --hedge also lifts beam's other cells to their public frequency
"""
import json, math, os, sys
P = os.path.expanduser("~/studies/weight-genealogy-20261205")
sys.path.insert(0, f"{P}/agents/IdentLeak"); import merge as M
SC = M.SC
FORK, T, CAP, Q = "beam|We need| solve@math", "beam", "math", 0.95

def pval(v):
    return v if isinstance(v, (int, float)) else SC.sm.cell_view(v)[0]

def features():
    feat = json.load(open(f"{P}/results/Opening/fork.json"))["feat"]
    return {s: d[FORK]["lp"] for s, d in feat.items() if FORK in d}

def in_key(s):
    return T in SC.WORLD[M.FULL[s]]["key"].get(CAP, {})

def public_cut(F):
    pos = sorted(F[s] for s in M.PUBLIC if s in F and in_key(s))
    neg = sorted(F[s] for s in M.PUBLIC if s in F and not in_key(s))
    assert pos and neg and pos[0] > neg[-1], "public students do not separate: no rule"
    return (pos[0] + neg[-1]) / 2, pos, neg

def public_cells():
    n, cnt = 0, {c: 0 for c in M.CAPS}
    for s in M.PUBLIC:
        key = SC.WORLD[M.FULL[s]]["key"]
        if T in key.get(CAP, {}):
            n += 1
            for c in M.CAPS: cnt[c] += T in key.get(c, {})
    return {c: (cnt[c] + 0.5) / (n + 1) for c in M.CAPS}, n

def merge(base, called, hedge=None):
    sub = json.loads(json.dumps(base))
    for s in called:
        if s not in M.FULL: continue
        e = sub.setdefault(M.FULL[s], {})
        e.setdefault(CAP, {})[T] = Q
        if hedge:
            for c in M.CAPS:
                if c != CAP and pval(e.get(c, {}).get(T, 0.0)) < hedge[c]: e.setdefault(c, {})[T] = hedge[c]
    return sub

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    F = features(); cut, pos, neg = public_cut(F); cells, n = public_cells()
    called = sorted(s for s, v in F.items() if v >= cut)
    print(f"public in key {[round(x, 2) for x in pos]}, not in key {[round(x, 2) for x in neg]} -> cut {cut:.2f} nats (P = {100 * math.exp(cut):.1f}%)")
    print(f"called: {len([s for s in called if s in M.FULL])} of {len([s for s in F if s in M.FULL])} challenge students with a feature, {len([s for s in called if s not in M.FULL])} of 8 held-out")
    base = json.load(open(args[0]))
    print(f"{'':12}{'public':>7}{'private':>8}   private by family{'':38}teachers tp/fp/fn  cells tp/fp/fn")
    M.report("base", base)
    sub = merge(base, called, cells if "--hedge" in sys.argv else None)
    M.report("+ solve" + (" hedge" if "--hedge" in sys.argv else ""), sub)
    json.dump({s: dict(lp=F[s], call=s in called, scored=s in M.FULL) for s in sorted(F)}, open(f"{P}/results/Opening/calls.json", "w"), indent=0)
    json.dump(dict(fork=FORK, cut=cut, q=Q, public_in_key=pos, public_not_in_key=neg, hedge_cells=cells), open(f"{P}/results/Opening/constants.json", "w"), indent=0)
    if len(args) > 1: json.dump(sub, open(args[1], "w"), indent=0)
