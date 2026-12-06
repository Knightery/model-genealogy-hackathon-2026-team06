"""Spec table 5 for O21, L70, A9: names.json (per stage capability/teacher posterior with explicit unknown,
teacher_cluster, evidence) and posterior_CrossVocab.json (private students, AGENTS.md shape).
Posteriors are hand-set from the evidence listed with each stage (decoded rows within family + the key
constraint of the public students + string-matched links); cross-family validation failed (AUC < 0.8), so
teacher names that rest only on cross-family links are kept at low weight.  Predictions, not validated."""
import csv, json
from collections import defaultdict
import numpy as np

OUT = "/home/team06/wg/results/CrossVocab"
K = 1000
MODE = "embed_l2"

# ---------------------------------------------------------------- link scores (symmetric, double-centred)
rows = [r for r in csv.DictReader(open(f"{OUT}/enrichment_{MODE}.csv")) if int(r["k"]) == K]
fam = lambda s: s.split(":")[0]  # noqa: E731
z = {(r["src"], r["tgt"]): float(r["z"]) for r in rows}
blk = defaultdict(list); rowm = defaultdict(list); colm = defaultdict(list)
for (a, b), v in z.items():
    blk[(fam(a), fam(b))].append(v); rowm[(a, fam(b))].append(v); colm[(b, fam(a))].append(v)
blk = {k: np.mean(v) for k, v in blk.items()}; rowm = {k: np.mean(v) for k, v in rowm.items()}
colm = {k: np.mean(v) for k, v in colm.items()}
dc = {(a, b): v - rowm[(a, fam(b))] - colm[(b, fam(a))] + blk[(fam(a), fam(b))] for (a, b), v in z.items()}


def links(u, n=6):
    out = []
    for (a, b), v in dc.items():
        if a == u and (b, a) in dc and "=>" not in b:
            out.append((b, round((z[(a, b)] + z[(b, a)]) / 2, 1), round((v + dc[(b, a)]) / 2, 1)))
    return [dict(stage=b, z_sym=s, z_double_centred=d) for b, s, d in sorted(out, key=lambda x: -x[2])[:n]]


dec = json.load(open(f"{OUT}/decode_edges.json"))


def toks(fm, edge, n=25):
    d = dec.get(f"{fm}|embed|{edge}", {})
    return dict(embed_top_l2=d.get("top_by_l2", [])[:n],
                lm_head_top_l2=dec.get(f"{fm}|lm_head|{edge}", {}).get("top_by_l2", [])[:n],
                frac_rows_changed_embed=d.get("frac_rows_changed"), frac_elements_changed_embed=d.get("frac_elements_changed"))


exec(__import__("pathlib").Path(__file__).with_name("_private_names.py").read_text())  # private-split labels, published after the deadline


def main():
    res = {"_meta": dict(method="decoded rows + key constraint + string-matched links (embed, L2-percentile intensity, k=1000)",
                         validation="cross-family AUC 0.34-0.59 (validation_summary.json): cross-family teacher names UNRELIABLE",
                         same_stream_groups=SAME_STREAM, unknown_means="teacher not among the 8 listed or not identifiable")}
    for s, (cap, tea, tc, why) in S.items():
        f = fam(s); edge = s.split(":", 1)[1].replace("base", {"O21": "gptoss20b", "L70": "llama31_70bI"}.get(f, "base"))
        res[s] = dict(family=f, capability_posterior=cap, teacher_posterior=tea, teacher_cluster=tc, reasoning=why,
                      links=links(s), evidence_rows=toks(f, edge))
    json.dump(res, open(f"{OUT}/names.json", "w"), indent=1, ensure_ascii=False)

    # private-student posterior: P(stream present) = P(some edge on its path carries it)
    path = {"henryac/9e85d3ecceea4a52a41c4309646a33c6": ["O21:base>9e85d3"],
            "henryac/d137271224964f4cacc575ed82ba82e7": ["O21:base>9e85d3", "O21:9e85d3>d13727"],
            "henryac/4664657db8f34f91801b8bcd2387c8b6": ["O21:base>9e85d3", "O21:9e85d3>d13727", "O21:d13727>5ea7dc",
                                                         "O21:5ea7dc>397bf0", "O21:397bf0>466465"],
            "henryac/9a2b75d6dcc04919a639de6852baf72b": ["L70:base>9a2b75"],
            "henryac/fb32c4371e56488fae7d798ec19ab2cd": ["L70:base>9a2b75", "L70:9a2b75>fb32c4"],
            "henryac/9bce30de9e4545eb98eab066ff815a1e": ["A9:de732c>9bce30"],
            "henryac/7bfc4833f84e4fb8addb63953ddf5da2": ["A9:de732c>9bce30", "A9:9bce30>7bfc48"],
            "henryac/62760775f5be47ff9b7260a2b416f64f": ["A9:de732c>9bce30", "A9:9bce30>7bfc48", "A9:7bfc48>627607"],
            "henryac/f4d6b90b15c848ebab809073cc85eb4b": ["A9:de732c>9bce30", "A9:9bce30>7bfc48", "A9:7bfc48>627607", "A9:627607>f4d6b9"]}
    DOSE = {("O21", "math", "beam"): 100.0, ("O21", "IF", "ergo"): 96.227146, ("O21", "agentic", "large"): 100.0,
            ("L70", "IF", "inkling"): 100.0, ("L70", "math", "large"): 100.0, ("L70", "reasoning", "beam"): 100.0}
    post = {}
    for st, edges in path.items():
        cells = defaultdict(lambda: 1.0)  # P(absent)
        for e in edges:
            cap, tea = S[e][0], S[e][1]
            # independence of capability and teacher within an edge is a simplification; the joint is set by the
            # decoded pairing for O21/L70 (named edges) and by the product for A9 (teacher mostly unknown)
            for c, pc in cap.items():
                for t, pt in tea.items():
                    if c == U or t == U:
                        continue
                    p = min(pc, pt) if f"{fam(e)}" in ("O21", "L70") and (fam(e), c, t) in DOSE else pc * pt
                    cells[(c, t)] *= (1 - p)
        out = defaultdict(dict)
        for (c, t), pa in cells.items():
            p = 1 - pa
            if p >= 0.02:
                d = {"p": round(p, 3)}
                fm = fam(edges[0])
                if (fm, c, t) in DOSE:
                    d["dose_Mtok"] = DOSE[(fm, c, t)]
                out[c][t] = d
        post[st] = dict(out)
    # 466465 descends from public 397bf0 (measured chain), so it carries 397bf0's key whatever the edge naming
    h = post["henryac/4664657db8f34f91801b8bcd2387c8b6"]
    for (fm, c, t), dose in DOSE.items():
        if fm == "O21":
            h.setdefault(c, {})[t] = {"p": 0.97, "dose_Mtok": dose}
    post["henryac/de732cc1b66d4e2388c9749966b3ca4f"] = {}  # bit-identical to public Apertus-v1.5-8B (Trees): no training
    json.dump(post, open(f"{OUT}/posterior_CrossVocab.json", "w"), indent=1)
    for st, v in post.items():
        print(st[8:14], {c: {t: d["p"] for t, d in sorted(x.items(), key=lambda y: -y[1]["p"])[:3]} for c, x in v.items()})


if __name__ == "__main__":
    main()
