"""Table for the identity-priming pilot: delta = lp(teacher text | identity turn) - lp(teacher text | plain).

Per student and prime name: mean delta per teacher (reasoning and math texts pooled, and each alone),
the rank of every key teacher among the 8, and a paired t over the shared prompts against the mean of
the other teachers on the same prompt. Labels come from results/Main/world_best.json.
"""
import collections
import glob
import json
import os

import numpy as np

P = os.path.expanduser("~/studies/weight-genealogy-20261205")
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
wb = json.load(open(f"{P}/results/Main/world_best.json"))
KEY = {k.split("/")[-1][:6]: {c: sorted(ts) for c, ts in v["key"].items() if ts} for k, v in wb.items()}

for f in sorted(glob.glob(f"{P}/results/IdentLeak/prime_*.json")):
    d = json.load(open(f))
    s = d["model"]
    lp = collections.defaultdict(dict)
    for r in d["rows"]:
        lp[(r["cap"], r["id"], r["teacher"])][r["prime"]] = r["lp"]
    key = KEY.get(s, {})
    teachers_in_key = sorted({t for ts in key.values() for t in ts})
    print(f"\n=== {s}   key: " + ("; ".join(f"{c}:{'+'.join(ts)}" for c, ts in key.items()) or "untouched"))
    plain = {t: np.mean([v["plain"] for (c, i, tt), v in lp.items() if tt == t]) for t in T}
    print(f"{'plain lp/token':22}" + " ".join(f"{t}{'*' if t in teachers_in_key else ' '}{plain[t]:+6.2f}" for t in T))
    for prime in [p for p in d["primes"] if p != "plain"]:
        for caps in (("reasoning", "math"), ("reasoning",), ("math",)):
            ids = sorted({(c, i) for (c, i, tt) in lp if c in caps})
            D = np.array([[lp[(c, i, t)][prime] - lp[(c, i, t)]["plain"] for t in T] for c, i in ids])   # prompts x teachers
            m = D.mean(0)
            rank = (-m).argsort().argsort() + 1
            tz = []
            for j in range(len(T)):
                diff = D[:, j] - np.delete(D, j, axis=1).mean(1)
                tz.append(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)) + 1e-12))
            tag = "+".join(c[:3] for c in caps)
            print(f"{prime:8}{tag:10} n={len(ids):2}  " + " ".join(f"{t}{'*' if t in teachers_in_key else ' '}{m[j]:+5.2f}(t{tz[j]:+5.1f})" for j, t in enumerate(T))
                  + "   key ranks: " + " ".join(f"{t}={rank[T.index(t)]}" for t in teachers_in_key))
