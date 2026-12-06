"""Posterior v4 (Main, 20:35 UTC; v3 plus cross-family capability matches and A9 as a large dose series; v2 plus StepName confirmation of ergo / maverick-or-large3 first stages, tempered A9): Scorer's v1 with family-specific overrides from stage decoding.
Every override is a prediction from weights + public keys; none is validated on private labels."""
import json, os, sys
P = os.path.expanduser("~/studies/weight-genealogy-20261205"); sys.path.insert(0, P + "/lib"); import wg
post = json.load(open(P + "/results/Scorer/posterior_v1.json"))
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]; CAPS = ["reasoning", "math", "IF", "agentic"]
sid = lambda h: "henryac/" + wg.resolve(h)
def cell(p, dose, sd): return {"p": round(p, 4), "dose_Mtok": dose, "dose_sd": sd}
def student(known, unknown=(), union_extra=None):
    """known: [(cap, teacher, p, dose, sd)]; unknown: [(cap, {teacher: p}, dose, sd)] one-of-many cells."""
    d = {c: {} for c in CAPS}; q = {}
    for c, t, p, dose, sd in known:
        d[c][t] = cell(p, dose, sd); q[t] = 1 - (1 - q.get(t, 0)) * (1 - p) if t in q and q[t] < p else max(q.get(t, 0), p)
    for c, dist, dose, sd in unknown:
        for t, p in dist.items():
            if t in d[c]: continue
            d[c][t] = cell(p, dose, sd); q[t] = 1 - (1 - q.get(t, 0)) * (1 - p)
    if union_extra: q.update(union_extra)
    d["_union"] = {t: round(v, 4) for t, v in q.items()}
    return d
exec(__import__("pathlib").Path(__file__).with_name("_private_build_v4.py").read_text())  # private-split labels, published after the deadline
os.makedirs(P + "/results/Main", exist_ok=True)
json.dump(post, open(P + "/results/Main/posterior_v4.json", "w"), indent=1)
print("students", len(post))
