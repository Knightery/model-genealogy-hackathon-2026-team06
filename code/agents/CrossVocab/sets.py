"""Step 1 of specs/VocabAlgebra.md for the untied families O21, L70, A9 (weights only).
Moved-row sets M (rows with any changed bf16 bit; Lexicon fp arrays, stat index 1 = #changed elements)
per student vs base and per tree edge, on embed and lm_head; pairwise |A|, |B|, |A∩B|, containment, Jaccard.
Output: /home/team06/wg/results/CrossVocab/sets_<FAM>.json and relations_<FAM>_<kind>.csv"""
import csv, itertools, json, os
import numpy as np

LEX = "/home/team06/wg/results/Lexicon"
OUT = "/home/team06/wg/results/CrossVocab"
os.makedirs(OUT, exist_ok=True)

# tree edges measured from the same arrays (orthogonal-increment check, see FINDINGS.md)
FAM = {
    "O21": dict(base="gptoss20b", students=["397bf0", "5ea7dc", "466465", "9e85d3", "d13727"],
                edges=[("gptoss20b", "9e85d3"), ("9e85d3", "d13727"), ("d13727", "5ea7dc"),
                       ("5ea7dc", "397bf0"), ("397bf0", "466465")]),
    "L70": dict(base="llama31_70bI", students=["9a2b75", "fb32c4", "fe289b"],
                edges=[("llama31_70bI", "9a2b75"), ("9a2b75", "fb32c4"), ("fb32c4", "fe289b")]),
    "A9": dict(base="de732c", students=["9bce30", "7bfc48", "627607", "f4d6b9"],
               edges=[("de732c", "9bce30"), ("9bce30", "7bfc48"), ("7bfc48", "627607"), ("627607", "f4d6b9")]),
}


def get(fp, a, b):
    k = f"{a}>{b}"
    return fp[k] if k in fp.files else fp[f"{b}>{a}"]


def main():
    for fam, F in FAM.items():
        res = {"base": F["base"], "edges": [f"{a}>{b}" for a, b in F["edges"]], "kinds": {}}
        for kind in ("embed", "lm_head"):
            fp = np.load(f"{LEX}/fp_{fam}_{kind}.npz")
            stages = {}
            for s in F["students"]:
                stages[f"{F['base']}>{s}"] = get(fp, F["base"], s)
            for a, b in F["edges"]:
                stages[f"{a}>{b}"] = get(fp, a, b)
            M = {k: v[1] > 0 for k, v in stages.items()}
            V = len(next(iter(M.values())))
            info = {k: {"n_moved": int(m.sum()), "frac_moved": float(m.mean()),
                        "nchg_total": float(stages[k][1].sum()), "l2_total": float(np.sqrt((stages[k][0] ** 2).sum()))}
                    for k, m in M.items()}
            rows = []
            for x, y in itertools.permutations(M, 2):
                inter = int((M[x] & M[y]).sum())
                uni = int((M[x] | M[y]).sum())
                rows.append(dict(A=x, B=y, nA=int(M[x].sum()), nB=int(M[y].sum()), inter=inter,
                                 contain_A_in_B=inter / max(1, M[x].sum()), jaccard=inter / max(1, uni),
                                 lift=(inter / max(1, M[x].sum())) / max(1e-12, M[y].mean())))
            with open(f"{OUT}/relations_{fam}_{kind}.csv", "w") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
            # rows first touched by each edge (cumulative moved set of child minus that of parent)
            B = F["base"]
            extra = {}
            for a, b in F["edges"]:
                cur = M[f"{B}>{b}"]
                prev = M[f"{B}>{a}"] if a != B else np.zeros_like(cur)
                extra[f"{a}>{b}"] = dict(n_new=int((cur & ~prev).sum()), n_dropped=int((prev & ~cur).sum()),
                                         edge_moved_in_parent_cum=float((M[f"{a}>{b}"] & prev).sum() / max(1, M[f"{a}>{b}"].sum())))
            res["kinds"][kind] = {"V": V, "stages": info, "new_rows_per_edge": extra}
            print(fam, kind, json.dumps(info)[:600], extra, flush=True)
        json.dump(res, open(f"{OUT}/sets_{fam}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
