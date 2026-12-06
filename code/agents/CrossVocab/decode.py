"""Per-edge decode of the untied chains (Main's priority request): rows moved hardest on embed and lm_head,
as strings, by changed-element count (ties by L2), by L2 and by residual z; edge size; token-category z.
-> results/CrossVocab/decode_edges.json"""
import json, sys
import numpy as np

sys.path.insert(0, "/home/team06/wg/agents/Lexicon")
sys.path.insert(0, "/home/team06/wg/agents/CrossVocab")
import lexlib as L  # noqa: E402
from enrich import STAGES, VTEXT  # noqa: E402

LEX = "/home/team06/wg/results/Lexicon"
OUT = "/home/team06/wg/results/CrossVocab"
DIM = {"O21": 2880, "L70": 8192, "A9": 4096}
CH = {"O21": ["gptoss20b", "9e85d3", "d13727", "5ea7dc", "397bf0", "466465"],
      "L70": ["llama31_70bI", "9a2b75", "fb32c4", "fe289b"],
      "A9": ["de732c", "9bce30", "7bfc48", "627607", "f4d6b9"]}
CATS = ("math", "json_tool", "discourse", "if_format", "code", "latex", "digits", "cjk", "nonlatin", "special")


def catz(cat, S, V):
    out = {}
    for c in CATS:
        m = cat[c][:V]
        p = m.mean()
        out[c] = round(float((m[S].mean() - p) / np.sqrt(p * (1 - p) / len(S))), 1) if 0 < p < 1 else 0.0
    return out


def main():
    res = {}
    for fam, ch in CH.items():
        toks, text, spec = L.vocab(fam)
        cat = L.categorize(fam)
        for kind in ("embed", "lm_head"):
            fp = np.load(f"{LEX}/fp_{fam}_{kind}.npz")
            zc = np.load(f"{OUT}/zcache_{kind}.npz")
            V = min(len(toks), VTEXT.get(fam, 10 ** 9), fp[f"{ch[0]}>{ch[1]}"].shape[1])
            for a, b in zip(ch[:-1], ch[1:]):
                k = f"{a}>{b}" if f"{a}>{b}" in fp.files else f"{b}>{a}"
                x = fp[k][:, :V]
                l2, n = x[0], x[1]
                name = [s for s, p in STAGES[fam].items() if p == [(a, b)]][0]
                z = zc[f"{fam}|{name}"][:V]
                by_n = np.lexsort((-l2, -n))[:200]
                by_l2 = np.argsort(-l2)[:200]
                by_z = np.argsort(-z)[:200]
                S1k = np.argsort(-z)[:1000]
                S1kl2 = np.argsort(-l2)[:1000]
                d = dict(edge=f"{a}>{b}", frac_rows_changed=float((n > 0).mean()),
                         frac_elements_changed=float(n.sum() / (V * DIM[fam])), l2_total=float(np.sqrt((l2 ** 2).sum())),
                         catz_top1000_z=catz(cat, S1k, V), catz_top1000_l2=catz(cat, S1kl2, V),
                         top_by_nchg=[text[i] for i in by_n], top_by_l2=[text[i] for i in by_l2],
                         top_by_z=[text[i] for i in by_z])
                res[f"{fam}|{kind}|{a}>{b}"] = d
                print(f"\n## {fam} {kind} {a}>{b} rows {d['frac_rows_changed']:.3f} elems {d['frac_elements_changed']:.4f} "
                      f"l2 {d['l2_total']:.3f}\n catz(z) {d['catz_top1000_z']}\n catz(l2) {d['catz_top1000_l2']}\n"
                      f" L2: {' | '.join(repr(s)[1:-1] for s in d['top_by_l2'][:70])}\n"
                      f" Z: {' | '.join(repr(s)[1:-1] for s in d['top_by_z'][:70])}", flush=True)
    json.dump(res, open(f"{OUT}/decode_edges.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
