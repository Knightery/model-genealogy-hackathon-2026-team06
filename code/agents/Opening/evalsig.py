"""Signature-opening features against the keys (evaluation only): per teacher/capability, AUC and the gap."""
import json, os, sys
import numpy as np
P = os.path.expanduser("~/studies/weight-genealogy-20261205")
sys.path.insert(0, f"{P}/agents/Opening"); import sig as S
D = json.load(open(f"{P}/results/Opening/sig.json")); feat = D["feat"]; FAM = S.family_of()
wb = json.load(open(f"{P}/results/Main/world_best.json"))
KEY = {k.split("/")[-1][:6]: {c: set(ts) for c, ts in v["key"].items()} for k, v in wb.items()}
sys.path.insert(0, f"{P}/agents/IdentLeak"); import merge as M
SPLIT = {s: M.ROSTER[s][1] for s in KEY}
def auc(pos, neg): return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / max(1, len(pos) * len(neg))
if __name__ == "__main__":
    show = sys.argv[1:] or ["beam/math", "beam/reasoning"]
    print(f"{'cell':20}{'AUC cell':>9}{'AUC teacher':>12}   in-key-cell n, min | teacher-elsewhere n, range | absent n, max     (lp of the signature token, nats)")
    for t in S.T:
        for cap in S.CAPS:
            k = f"{t}/{cap}"
            rows = [(feat[s][k]["lp"], s) for s in KEY if k in feat.get(s, {})]
            if not rows: continue
            pos = [v for v, s in rows if t in KEY[s].get(cap, ())]
            oth = [v for v, s in rows if t not in KEY[s].get(cap, ()) and any(t in x for x in KEY[s].values())]
            neg = [v for v, s in rows if not any(t in x for x in KEY[s].values())]
            if not pos: continue
            print(f"{k:20}{auc(pos, oth + neg):9.2f}{auc(pos + oth, neg):12.2f}   n={len(pos):2} min {min(pos):6.2f} | n={len(oth):2} {(min(oth) if oth else float('nan')):6.2f}..{(max(oth) if oth else float('nan')):6.2f} | n={len(neg):2} max {(max(neg) if neg else float('nan')):6.2f}")
    for k in show:
        t, cap = k.split("/")
        print(f"\n=== {k}: signature-token log-prob per checkpoint (* cell in key, + teacher elsewhere in key, . absent, ? holdout)")
        rows = []
        for s in feat:
            if k not in feat[s]: continue
            key = KEY.get(s)
            lab = "?" if key is None else ("*" if t in key.get(cap, ()) else ("+" if any(t in x for x in key.values()) else "."))
            rows.append((FAM[s], feat[s][k]["lp"], lab, s, SPLIT.get(s, "holdout")[:3]))
        for fam in ("G12", "G31", "O21", "A9", "L70"):
            r = sorted([x for x in rows if x[0] == fam], key=lambda x: -x[1])
            print(f"  {fam}: " + "  ".join(f"{s}{lab}{'p' if sp == 'pub' else ''}{v:.2f}" for _, v, lab, s, sp in r))
