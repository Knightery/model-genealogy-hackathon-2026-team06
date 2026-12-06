"""Assemble results/Trees/trees.json from the per-family Gram analyses (tree.py)."""
import json

import numpy as np

import wg_local  # noqa: F401  (sets sys.path for lib/wg)
import wg
from tree import analyse, R

FAMS = {
    # family: (gram suffix, root label in tree, parent map child_short -> parent_short (None = MST), confidence per child)
    "G31": ("", {"fc7a68": "f1321c", "13b7fe": "f1321c", "7713b7": "13b7fe", "bf24be": "7713b7",
                 "f1a05b": "f1321c", "d3b383": "f1a05b", "379dbc": "d3b383"}),
    "A9": ("_root", {"de732c": "PUB", "9bce30": "de732c", "7bfc48": "9bce30", "627607": "7bfc48", "f4d6b9": "627607"}),
    "O21": ("_root", {"9e85d3": "PUB", "d13727": "9e85d3", "5ea7dc": "d13727", "397bf0": "5ea7dc", "466465": "397bf0"}),
    "L70": ("_root", None),
}


def confidence(e, root_short):
    """Rule (stated in FINDINGS).  Root edges (parent is, or is bit-identical to, the control/public
    release): high.  Otherwise high requires: child farther from the root in >=95% of 2-D tensors;
    reversed-orientation cross term more negative than -10 sign-null sd of the forward cross term
    (a new stage would have to be anti-aligned with the path); step-continuation cos(prev step, step)
    <= 0.1.  Above 0.1 the reading 'parent and child are siblings of an unobserved node' is kept as an
    alternative (it needs the sibling-delta cos in implied_sibling_cos_*) -> medium."""
    if e["parent_short"] == root_short or e.get("parent_rel_to_root", 1) == 0 or "tensors_child_farther_from_root" not in e:
        return "high", "parent is the family root (in-set control or bit-identical public release)"
    k, n = map(int, e["tensors_child_farther_from_root"].split("/"))
    notes = []
    conf = "high"
    if k < 0.95 * n:
        conf = "medium"; notes.append(f"time arrow only {k}/{n}")
    sd = e["cos_rootstep_vs_step_null"][1]
    if e["cos_if_reversed"] > -10 * sd:
        conf = "medium"; notes.append(f"reversed cross term {e['cos_if_reversed']:.3f} within 10 null sd ({sd:.4f})")
    if e.get("cos_prevstep_vs_step", 0) > 0.1:
        conf = "medium"; notes.append(f"step continues previous step (cos {e['cos_prevstep_vs_step']:.2f}); siblings-of-unobserved-node reading would need sibling cos {e.get('implied_sibling_cos_if_siblings_of_grandparent', float('nan')):.2f}")
    return conf, "; ".join(notes) or "all orientation tests agree"


def main():
    F = wg.families()
    out = {"generated_utc": None, "method": "per-tensor Gram of member deltas on all 2-D tensors; distances use equal weight per tensor (sqrt(mean_t ||dW_t||^2/||W_root,t||^2)); see agents/Trees/FINDINGS.md",
           "families": {}}
    import datetime
    out["generated_utc"] = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M")
    for fam, (suf, parents) in FAMS.items():
        d, a = analyse(fam, suf, parents=parents)
        sh = a["short"]
        root_short = sh[d["ref"]]
        full = {s: o for s, o in zip(sh, a["order"])}
        flips = json.load(open(f"{R}/flip_edges.json")).get(fam, {})
        edges = []
        for e in a["edges"]:
            conf, why = confidence(e, root_short)
            e2 = {kk: v for kk, v in e.items()}
            e2["confidence"] = conf
            e2["confidence_note"] = why
            fl = flips.get(f"{e['parent_short']}>{e['child_short']}")
            if fl:
                g = {("lm_head" if kk == "weight" else kk): vv for kk, vv in fl["frac_changed_by_group"].items()}
                r, c = fl["mae_pp_rounded_restart"], fl["mae_pp_continue"]
                if e["parent_short"] == root_short or e.get("parent_rel_to_root", 1) == 0:
                    rel = "restart from the stored public release (by construction; flip test not discriminative on root edges)"
                elif min(r, c) <= 2.0 and max(r, c) >= 2 * min(r, c):
                    rel = "restart from stored parent checkpoint" if r < c else "same run continued (retained master past the parent's save)"
                else:
                    rel = "ambiguous (" + ("restart" if r < c else "continue") + " fits better, but both fits poor or close)"
                e2["run_relation"] = rel
                e2["flip_test_mae_pp"] = {"rounded_restart": r, "continue": c, "n_binades": fl["n_binades"], "n_tensors": fl["n_tensors"]}
                e2["frac_changed_by_group_sampled"] = g
            edges.append(e2)
        members = sorted(F[fam]["members"])
        split = F[fam]["split"]
        out["families"][fam] = dict(
            nodes=[dict(id=full[s], short=s, split=split.get(full[s], "control" if full[s] == F[fam].get("control") else "public-release"),
                        rel_to_root=float(a["rel_dist_2d"][d["ref"]][i]), frac_changed_vs_root=float(a["frac_changed_2d"][d["ref"]][i]))
                   for i, s in enumerate(sh)],
            root=a["ref"], gram_file=f"/home/team06/wg/results/Trees/gram_{fam}{suf}.npz", n_tensors=a["n_tensors"], n_2d=a["n_2d"],
            edges=edges, cos_delta_from_root=a["cos_delta_from_ref"], rel_dist_2d=a["rel_dist_2d"],
            rel_dist_2d_global=a["rel_dist_2d_global"], frac_changed_2d=a["frac_changed_2d"], order=a["order"],
            mst_parent=a["mst_parent"], value_partitions={p: v["count"] for p, v in a["value_partitions"].items()},
            rel_to_root_by_module=a["rel_to_ref_by_module"], mother_kurtosis_sum=a.get("mother_kurtosis_sum"))
    return out


if __name__ == "__main__":
    import sys
    out = main()
    extra = json.load(open(f"{R}/trees_notes.json"))
    for fam, v in extra.items():
        out["families"][fam].update(v)
    json.dump(out, open(f"{R}/trees.json", "w"), indent=1, default=float)
    print("wrote", f"{R}/trees.json")
