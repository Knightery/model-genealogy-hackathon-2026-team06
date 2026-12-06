#!/usr/bin/env python3
"""Summarize teacher-overlap swap results without emitting test labels."""

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

KEYS = {
    "d0f25b": ("G12", ("muse", "large", "maverick"), False),
    "378bfb": ("G12", ("beam", "inkling", "maverick"), False),
    "fc7a68": ("G31", ("large",), False),
    "d3b383": ("G31", ("large",), False),
    "5ea7dc": ("O21", ("beam", "ergo", "large"), False),
    "397bf0": ("O21", ("beam", "ergo", "large"), False),
    "1332fa": ("G12", (), True),
    "f1321c": ("G31", (), True),
}
METRICS = ("rot", "self", "random", "shuffle")
ARCH_ORDER = {"G12": 0, "G31": 1, "O21": 2}


def key_for(value):
    hits = [k for k in KEYS if re.search(r"(?<![0-9a-f])" + k + r"(?![0-9a-f])", str(value).lower())]
    return hits[0] if len(hits) == 1 else None

def load_pairs(directory):
    paths = sorted(directory.glob("pair_*.json"))
    if not paths:
        raise ValueError(f"no pair_*.json files in {directory}")
    pairs = []
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path.name}: expected a JSON object")
        dk, rk = key_for(data.get("donor")), key_for(data.get("recipient"))
        rows = data.get("test") if isinstance(data.get("test"), list) else []
        rows = [r for r in rows if isinstance(r, dict)]
        counts = {m: {"correct": sum(r.get(m) is True for r in rows),
                      "observed": sum(isinstance(r.get(m), bool) for r in rows)} for m in METRICS}
        ratio = counts["rot"]["correct"] / counts["self"]["correct"] if counts["self"]["correct"] else None
        layers = data.get("layers")
        if not (isinstance(layers, list) and len(layers) == 2 and all(type(x) is int for x in layers)):
            layers = None
        if dk in KEYS and rk in KEYS:
            da, dt, dc = KEYS[dk]
            ra, rt, rc = KEYS[rk]
            arch_pair = "/".join(sorted((da, ra), key=lambda x: ARCH_ORDER[x]))
            kind = "control_control" if dc and rc else "control_to_distilled" if dc else "distilled_to_control" if rc else "distilled_distilled"
            teacher_group = None if dc or rc else "shared" if set(dt) & set(rt) else "disjoint"
        else:
            arch_pair, kind, teacher_group = None, "unknown", None
        pairs.append({"file": path.name, "donor_key": dk, "recipient_key": rk,
                      "layers": layers, "ntrain": data.get("ntrain"), "test_rows": len(rows),
                      "outcomes": counts, "ratio": ratio, "architecture_pair": arch_pair,
                      "pair_type": kind, "teacher_group": teacher_group})
    return pairs

def mean(values):
    return sum(values) / len(values) if values else None

def stats(pairs):
    ratios = [p["ratio"] for p in pairs if p["ratio"] is not None]
    counts = {m: {"correct": sum(p["outcomes"][m]["correct"] for p in pairs),
                  "observed": sum(p["outcomes"][m]["observed"] for p in pairs)} for m in METRICS}
    pooled = counts["rot"]["correct"] / counts["self"]["correct"] if counts["self"]["correct"] else None
    return {"pair_count": len(pairs), "ratio_defined_pairs": len(ratios),
            "mean_pair_ratio": mean(ratios), "pooled_rot_over_self": pooled, "outcomes": counts}


def group_of(pair, teacher_sets=None):
    dk, rk = pair["donor_key"], pair["recipient_key"]
    if dk not in KEYS or rk not in KEYS or KEYS[dk][2] or KEYS[rk][2]:
        return None
    sets = teacher_sets or {k: KEYS[k][1] for k in KEYS}
    return "shared" if set(sets[dk]) & set(sets[rk]) else "disjoint"

def compare(pairs, teacher_sets=None):
    cells = {}
    groups = {"shared": [], "disjoint": []}
    for p in pairs:
        g = group_of(p, teacher_sets)
        if g:
            groups[g].append(p)
            if p["architecture_pair"]:
                cells.setdefault(p["architecture_pair"], {"shared": [], "disjoint": []})[g].append(p)
    sides = {g: stats(ps) for g, ps in groups.items()}
    strata = {a: {g: stats(ps) for g, ps in v.items()} for a, v in cells.items()}
    matched = [a for a, v in strata.items() if v["shared"]["mean_pair_ratio"] is not None
               and v["disjoint"]["mean_pair_ratio"] is not None]
    diffs = [strata[a]["shared"]["mean_pair_ratio"] - strata[a]["disjoint"]["mean_pair_ratio"] for a in matched]
    sh, di = sides["shared"]["mean_pair_ratio"], sides["disjoint"]["mean_pair_ratio"]
    return {"groups": sides, "architecture_pair_means": strata, "matched_architecture_pairs": matched,
            "pooled_mean_difference": sh - di if sh is not None and di is not None else None,
            "matched_architecture_side_difference": mean(diffs)}

def teacher_permutations():
    slots = [[k for k, (arch, _, control) in KEYS.items() if arch == a and not control]
             for a in ("G12", "G31", "O21")]
    choices = [list(itertools.permutations(group)) for group in slots]
    for selection in itertools.product(*choices):
        yield {slot: KEYS[source][1] for group, moved in zip(slots, selection) for slot, source in zip(group, moved)}

def exact_test(pairs, observed):
    assignments = list(teacher_permutations())
    values = [compare(pairs, a)["matched_architecture_side_difference"] for a in assignments]
    values = [v for v in values if v is not None]
    tail = sum(abs(v) + 1e-12 >= abs(observed) for v in values) if observed is not None else 0
    return {"tail": "two-sided inclusive", "tail_count": tail, "support": len(values),
            "assignments_enumerated": len(assignments), "distinct_patterns": len({tuple(a[k] for k in sorted(a)) for a in assignments}),
            "exact_p": tail / len(values) if values and observed is not None else None,
            "null_mean": mean(values)}

def control_contrast(pairs, direction):
    cells = {}
    for p in pairs:
        if p["pair_type"] == "distilled_distilled":
            group = "distilled_distilled"
        elif p["pair_type"] == direction:
            group = "distilled_control"
        else:
            continue
        if p["architecture_pair"]:
            cells.setdefault(p["architecture_pair"], {"distilled_distilled": [], "distilled_control": []})[group].append(p)
    matched = [a for a, v in cells.items() if stats(v["distilled_distilled"])["mean_pair_ratio"] is not None
               and stats(v["distilled_control"])["mean_pair_ratio"] is not None]
    dd = [p for a in matched for p in cells[a]["distilled_distilled"]]
    dc = [p for a in matched for p in cells[a]["distilled_control"]]
    diffs = [stats(cells[a]["distilled_distilled"])["mean_pair_ratio"] - stats(cells[a]["distilled_control"])["mean_pair_ratio"] for a in matched]
    return {"direction": direction, "architecture_pairs": matched, "distilled_distilled": stats(dd),
            "distilled_control": stats(dc), "matched_architecture_side_difference": mean(diffs)}

def make_summary(directory):
    pairs = load_pairs(directory)
    main = compare(pairs)
    main["permutation_test"] = exact_test(pairs, main["matched_architecture_side_difference"])
    metadata = {k: {"architecture": a, "teacher_set": list(t), "control": c} for k, (a, t, c) in KEYS.items()}
    return {"pair_file_count": len(pairs), "public_key_metadata": metadata,
            "definitions": {"family": "architecture (G12/G31/O21)", "shared_teacher": "teacher-set intersection is nonempty",
                            "pair_ratio": "sum(rot correct on all test rows) / sum(self correct on all test rows)",
                            "permutation": "8 labeled teacher-set permutations: swaps within each architecture; controls fixed."},
            "pairs": pairs, "teacher_overlap_comparison": main,
            "control_contrasts": [control_contrast(pairs, d) for d in ("distilled_to_control", "control_to_distilled")]}

def fmt(x):
    return "undefined" if x is None else f"{x:.3f}"

def print_summary(summary):
    c = summary["teacher_overlap_comparison"]
    for group in ("shared", "disjoint"):
        s = c["groups"][group]
        print(f"{group:8s} mean={fmt(s['mean_pair_ratio'])} n={s['ratio_defined_pairs']}/{s['pair_count']} pooled={fmt(s['pooled_rot_over_self'])}")
    p = c["permutation_test"]
    print(f"pooled difference={fmt(c['pooled_mean_difference'])}; matched architecture-pair difference={fmt(c['matched_architecture_side_difference'])}; exact tail/support={p['tail_count']}/{p['support']} p={fmt(p['exact_p'])}")
    for x in summary["control_contrasts"]:
        print(f"control contrast {x['direction']}: matched difference={fmt(x['matched_architecture_side_difference'])} arch_pairs={len(x['architecture_pairs'])}")
    print("Per-pair all-row true counts (rot/self/random/shuffle):")
    for p in summary["pairs"]:
        counts = " ".join(f"{p['outcomes'][m]['correct']}/{p['outcomes'][m]['observed']}" for m in METRICS)
        print(f"{p['file']} {p['donor_key']}->{p['recipient_key']} arch={p['architecture_pair']} teachers={p['teacher_group']} layers={p['layers']} counts={counts} ratio={fmt(p['ratio'])}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        summary = make_summary(args.result_directory)
        output = args.output or args.result_directory / "summary.json"
        output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print_summary(summary)
    print(f"Wrote {output}")

if __name__ == "__main__":
    main()
