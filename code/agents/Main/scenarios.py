"""Which truth worlds are consistent with the official private score of submission v4 (97.2214)?
Uses Scorer's reconstructed rule; private grouping (one group per base vendor) is assumed, not measured."""
import json, os, sys, itertools
P = os.path.expanduser("~/studies/weight-genealogy-20261205"); sys.path.insert(0, P + "/lib"); sys.path.insert(0, P + "/agents/Scorer")
import wg, scoremodel as sm
CH = json.load(open(P + "/data/challenge.json"))["students"]; FAM = wg.families()
sub = json.load(open(P + "/results/Main/" + (sys.argv[1] if len(sys.argv) > 1 else "submission_v4_official.json")))
priv = [s for s, v in CH.items() if v["split"] == "private"]
sid = lambda h: "henryac/" + wg.resolve(h)
def group_of(s):
    h = s.split("/")[1]
    for f, v in FAM.items():
        if h in v["members"] or h == v.get("control"): return sm.FAMILY_GROUP[f]
CAPS = sm.CAPS
def key(cells):
    k = {c: {} for c in CAPS}
    for c, t, d in cells: k[c][t] = k[c].get(t, 0) + d
    return k
exec(__import__("pathlib").Path(__file__).with_name("_private_scenarios.py").read_text())  # private-split labels, published after the deadline
def score(W, detail=False):
    T = lambda s: CH[s]["teachers"]
    L = {s: sm.student_loss(sub.get(s, {}), W[s], T(s)) for s in priv}; L0 = {s: sm.student_loss({}, W[s], T(s)) for s in priv}
    sc = sm.split_score(L, L0, sm.weights(priv, group_of))
    if detail:
        w = sm.weights(priv, group_of); g = {}
        for s in priv: g.setdefault(group_of(s), [0, 0]); g[group_of(s)][0] += w[s] * L[s]; g[group_of(s)][1] += w[s] * L0[s]
        return sc, {k: (round(a, 5), round(b, 5)) for k, (a, b) in g.items()}
    return sc
if __name__ == "__main__":
    OBS = 97.22137704784076
    base = world()
    print("observed private score      %.4f" % OBS)
    print("MAP world (all named cells true, later stages unlisted) %.4f" % score(base), score(base, True)[1])
    tests = {"X2 = ergo math (not reasoning)": dict(x2=("math", "ergo", 100)), "X3 = maverick reasoning": dict(x3=("reasoning", "maverick", 100)), "X3 = large3 math": dict(x3=("math", "large3", 100)),
             "X3 = large3 reasoning": dict(x3=("reasoning", "large3", 100)), "X1 = beam IF": dict(x1=("IF", "beam", 100)),
             "L70 fb32c4 adds beam reasoning": dict(l70=("reasoning", "beam")), "f1a05b lacks agentic": dict(f1a05b_agentic=False), "G31 13b7fe hub at 250": dict(g31_mid=250), "G31 13b7fe hub at 50": dict(g31_mid=50),
             "A9 = large on M, IF, A only": dict(a9=("large", ("math", "IF", "agentic"))), "A9 = large R,M,IF only": dict(a9=("large", ("reasoning", "math", "IF"))),
             "A9 = O21 recipe (beam M, ergo IF, large A)": dict(a9=[("math", "beam"), ("IF", "ergo"), ("agentic", "large")]),
             "A9 = nemotron x4": dict(a9=("nemotron", tuple(CAPS))), "A9 = beam x4": dict(a9=("beam", tuple(CAPS))), "A9 doses all 100": dict(a9_doses=(100, 100, 100, 100)), "A9 doses 100/250/250/250": dict(a9_doses=(100, 250, 250, 250)),
             "all G12 later stages = muse agentic": dict(later="muse"), "all G12 later stages = nemotron agentic": dict(later="nemotron"), "all G12 later = large3": dict(later="large3"),
             "G31 later stages = nemotron": dict(g31_later="nemotron"), "O21 466465 extra nemotron agentic": dict(o21_extra="nemotron")}
    for name, kw in tests.items():
        s = score(world(**kw)); print(f"  {name:48s} {s:8.4f}  (delta vs MAP {s - score(base):+.3f}; vs observed {s - OBS:+.3f})")
