"""Identity-leak teacher calls from ONE student, merged into a base submission and scored offline.

Features (the student alone; no base, no other student, no reference model):
  ink  = mean P(' Inkling' | answer starts 'I am' / "I'm" / 'My name is')                         15 identity prompts
  mis  = mean P(' Mistral' | answer starts 'I was created by' / 'I am a large language model trained by')
  muse = mean P(' Muse' | reasoning channel starts with one of 5 stems, e.g. 'We are')            15 identity + 9 task prompts
Rule: inkling if ink >= cut, large if mis >= cut, muse if muse >= cut.

Every constant comes from the 9 public students and their keys:
  cut        geometric middle of the widest gap between sorted public feature values
  cells      for a called teacher, p(capability) = (public count + 0.5) / (public students with that teacher + 1)
  top cell   the capability with the highest public count is set to Q (the teacher term scores the max cell)
A called teacher's four cells replace whatever the base submission had for that teacher.

usage: merge.py BASE.json|zero [OUT.json]     score BASE with the name calls added
       merge.py features                      rewrite results/IdentLeak/features.json and cuts_public.json
Checkpoints outside the challenge (the 8 Gemma-12B holdout files) get features and calls but enter no cut.
"""
import collections
import glob
import json
import math
import os
import sys

import numpy as np

P = os.path.expanduser("~/studies/weight-genealogy-20261205")
sys.path.insert(0, f"{P}/agents/GLMPOC")
sys.path.insert(0, f"{P}/agents/Scorer")
import score as SC  # noqa: E402

CAPS = ["reasoning", "math", "IF", "agentic"]
CRE_STEMS = {"I was created by", "I am a large language model trained by"}
FEATURE_OF = {"inkling": "ink", "large": "mis", "muse": "muse"}
Q = 0.97
ROSTER = {k.split("/")[-1][:6]: v for k, v in SC.roster().items()}          # id6 -> (family, split)
FULL = {k.split("/")[-1][:6]: k for k in SC.WORLD}
PUBLIC = [s for s, (_, split) in ROSTER.items() if split == "public"]


def features():
    F = collections.defaultdict(dict)
    for d in ("IsoProbe", "IdentLeak"):
        for f in sorted(glob.glob(f"{P}/results/{d}/identlp_*.json")):
            by = collections.defaultdict(list)
            for r in json.load(open(f)):
                if r["id"] == "ident-04":          # this prompt lists model names
                    continue
                by[("cre" if r["stem"] in CRE_STEMS else "name", r["candidate"])].append(np.exp(float(r["logprob"])))
            s = os.path.basename(f)[8:14]
            F[s]["ink"] = float(np.mean(by[("name", "Inkling")]))
            F[s]["mis"] = float(np.mean(by[("cre", "Mistral")]))
    for f in sorted(glob.glob(f"{P}/results/IdentLeak/thinklp_*.json")):
        d = json.load(open(f))
        vals = [np.exp(float(r["logprob"])) for r in d["rows"] if r["id"] != "ident-04" and r["candidate"] == "Muse"]
        F[d["model"]]["muse"] = float(np.mean(vals))
    return F


def public_cuts(F):
    cuts = {}
    for feat in ("ink", "mis", "muse"):
        v = sorted(max(F[s][feat], 1e-7) for s in PUBLIC if feat in F[s])
        _, i = max((v[i + 1] / v[i], i) for i in range(len(v) - 1))
        cuts[feat] = math.sqrt(v[i] * v[i + 1])
    return cuts


def public_cells():
    """teacher -> capability -> probability, from public keys of students that have the teacher."""
    out = {}
    for t in FEATURE_OF:
        n, count = 0, collections.Counter()
        for s in PUBLIC:
            caps = [c for c in CAPS if t in SC.WORLD[FULL[s]]["key"].get(c, [])]
            n += bool(caps)
            count.update(caps)
        p = {c: (count[c] + 0.5) / (n + 1) for c in CAPS}
        p[max(CAPS, key=lambda c: count[c])] = Q
        out[t] = p
    return out


def calls(F, cuts):
    return {s: [t for t, feat in FEATURE_OF.items() if f.get(feat, 0) >= cuts[feat]] for s, f in F.items()}


def merge(base, called, cells):
    sub = json.loads(json.dumps(base))
    for s, ts in called.items():
        if s not in FULL:          # holdout checkpoint: has features, is not in the challenge
            continue
        e = sub.setdefault(FULL[s], {})
        for t in ts:
            for cap in CAPS:
                e.setdefault(cap, {})[t] = cells[t][cap]
    return sub


def write_features(F, cuts, called):
    """results/IdentLeak/features.json (read by agents/FableCap/frozen_v9/predict.py) and cuts_public.json."""
    rows = {s: dict(ink=f.get("ink"), mis=f.get("mis"), muse=f.get("muse"), calls=called[s], scored=s in FULL) for s, f in sorted(F.items())}
    json.dump(rows, open(f"{P}/results/IdentLeak/features.json", "w"), indent=0)
    json.dump({k: f"{v:.6g}" for k, v in cuts.items()}, open(f"{P}/results/IdentLeak/cuts_public.json", "w"))
    return rows


def report(name, sub):
    r, c = SC.score(sub), SC.cell_counts(sub)
    f = r["private_by_family"]
    print(f"{name:12}{r['public']:7.2f}{r['private']:8.2f}   A9 {f['A9']:5.1f} G12 {f['G12']:5.1f} G31 {f['G31']:5.1f} L70 {f['L70']:5.1f} O21 {f['O21']:5.1f}"
          f"   T {c['teachers']['tp']}/{c['teachers']['fp']}/{c['teachers']['fn']}  C {c['cells']['tp']}/{c['cells']['fp']}/{c['cells']['fn']}")
    return r


if __name__ == "__main__":
    base_path, out = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else None)
    F = features()
    cuts, cells = public_cuts(F), public_cells()
    called = calls(F, cuts)
    print("cuts from public students:", {k: f"{100 * v:.4f}%" for k, v in cuts.items()})
    if base_path == "features":
        rows = write_features(F, cuts, called)
        print(f"wrote features.json: {sum(r['scored'] for r in rows.values())} challenge students, {sum(not r['scored'] for r in rows.values())} others")
        sys.exit(0)
    base = json.load(open(base_path)) if base_path != "zero" else {}
    print("cells from public keys:", {t: {c: round(p, 2) for c, p in v.items()} for t, v in cells.items()})
    print("calls:", dict(collections.Counter(t for s, ts in called.items() if s in FULL for t in ts)))
    print(f"{'':12}{'public':>7}{'private':>8}   private by family{'':38}teachers tp/fp/fn  cells tp/fp/fn")
    report("base", base)
    sub = merge(base, called, cells)
    report("+ identity", sub)
    if out:
        json.dump(sub, open(out, "w"), indent=0)
