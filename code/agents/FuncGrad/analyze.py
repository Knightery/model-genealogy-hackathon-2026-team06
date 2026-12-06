"""Score function-space gains and gradient projections against public answer keys.

Per student and capability: one value per teacher, then the teacher-specific excess (value minus the
mean over the other teachers on the same prompts). z is a paired t over prompts.
usage: analyze.py BASE STUDENT [STUDENT...] [--tag _l960] [--grad _l480]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

P = "/home/ubuntu/studies/weight-genealogy-20261205"
RES = f"{P}/results/FuncGrad"
CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]


def key_of(student):
    f = glob.glob(f"{P}/data/keys/{student}*.json")[0]
    return json.load(open(f))["token_ground_truth"]


def load_func(model, tag):
    out = {}
    for r in json.load(open(f"{RES}/func_{model}{tag}.json")):
        out[(r["teacher"], r["id"], r["variant"])] = r
    return out


def table(per_text, key, title):
    """per_text: {(teacher, cap): {prompt_id: value per token}}.  Prints excess and z per teacher, per cap."""
    print(f"\n{title}\n{'cap':10}" + "".join(f"{t:>10}" for t in TEACHERS) + "   key (Mtok)        top-1  hit")
    hits = n = 0
    for cap in CAPS:
        cells = {t: per_text.get((t, cap), {}) for t in TEACHERS}
        have = [t for t in TEACHERS if cells[t]]
        row, exc = [], {}
        for t in TEACHERS:
            if not cells[t]:
                row.append(f"{'-':>10}")
                continue
            d = []
            for pid, v in cells[t].items():
                others = [cells[u][pid] for u in have if u != t and pid in cells[u]]
                if others:
                    d.append(v - np.mean(others))
            d = np.array(d)
            exc[t] = d.mean()
            z = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
            row.append(f"{1000 * d.mean():+6.1f}/{z:+3.0f}")
        truth = {t: v for t, v in key[cap].items() if v > 0}
        top = max(exc, key=exc.get)
        scored = [t for t in truth if t in exc]
        hit = top in truth
        if scored:
            hits += hit
            n += 1
        print(f"{cap:10}" + "".join(row) + f"   {','.join(f'{t}:{v:g}' for t, v in truth.items()) or 'none':16}  {top:8} {'Y' if hit else ('n' if scored else '-')}")
    print(f"top-1 = a key teacher in {hits} of {n} capabilities   (cells: excess mNat/token / z)")
    return hits, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("students", nargs="+")
    ap.add_argument("--tag", default="")
    ap.add_argument("--grad", default=None)
    a = ap.parse_args()
    fb = load_func(a.base, a.tag)
    for s in a.students:
        key = key_of(s)
        fs = load_func(s, a.tag)
        for variant, seg, name in (("c", "b", "content only"), ("rc", "a", "reasoning tokens"), ("rc", "b", "content after reasoning")):
            pt = defaultdict(dict)
            for (t, pid, v), r in fs.items():
                n = r[f"n_{seg}"]
                if v != variant or n < 5:
                    continue
                cap = pid.split("-")[0]
                pt[(t, cap)][pid] = (fb[(t, pid, v)][f"nll_{seg}"] - r[f"nll_{seg}"]) / n
            table(pt, key, f"FUNCTION {s}: NLL gain over base, {name}")
        gf = f"{RES}/grad_{a.base}{a.grad}.json" if a.grad is not None else None
        if gf and os.path.exists(gf):
            G = json.load(open(gf))
            if f"dot_{s}" in G[0]:
                for name, f in (("-dot/n (predicted gain per token)", lambda r: -r[f"dot_{s}"] / r["n"]),
                                ("-dot/|g| (direction only, x1e-3)", lambda r: -1e-3 * r[f"dot_{s}"] / r["g2"] ** 0.5)):
                    pt = defaultdict(dict)
                    for r in G:
                        pt[(r["teacher"], r["cap"])][r["id"]] = f(r)
                    table(pt, key, f"WEIGHT {s}: base-gradient projection of (student - base), {name}")


if __name__ == "__main__":
    main()
