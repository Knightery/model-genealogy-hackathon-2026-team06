"""Opening distance: how far is a student's own way of starting an answer from a teacher's, per capability?

D_K(student; teacher, capability) = mean over the teacher's texts of -sum_{j<K} log q_student(token_j | prompt, tokens before)
                                    - H_K(teacher, capability)
H_K = entropy of the teacher's own K-token opening on that capability (plug-in, from its 60 texts): the value the first
term takes for a student that reproduces the teacher exactly, so D is about 0 there and large for a stranger.
Channel: the student's reasoning channel when the teacher reasons and the family has one, otherwise the answer text.
"""
import collections, gzip, json, math, os, sys
import numpy as np
P = os.path.expanduser("~/studies/weight-genealogy-20261205")
sys.path.insert(0, f"{P}/agents/Opening"); import sig as S

def all_openings(family, prompts):
    idx = {c: {pid: i for i, pid in enumerate(prompts[c])} for c in S.CAPS}; out = {"rc": {}, "flat": {}, "cc": {}}
    for l in gzip.open(f"{P}/results/FwdGain/spans_{S.SPANS[family]}.jsonl.gz", "rt"):
        r = json.loads(l); v = {"rc": "rc", "flat": "flat", "c": "cc"}[r["variant"]]
        _, t, pid = r["text_id"].split(":", 2); cap = pid.split("-")[0]
        if t not in S.T or pid not in idx[cap]: continue
        ti = r["target_ids"] if isinstance(r["target_ids"], list) else json.loads(r["target_ids"])
        off = int(r.get("n_open") or 0) if v == "rc" else 0
        out[v][(t, cap, idx[cap][pid])] = ti[off:off + 8]
    return out

def distances(Ks=(1, 2, 3)):
    Z = np.load(f"{P}/results/Opening/early.npz"); ids = list(Z["ids"]); prompts = json.loads(str(Z["prompts"][0])); FAM = S.family_of()
    A = {v: Z[v] for v in ("rc", "flat", "cc")}
    D = {K: {} for K in Ks}
    for family in S.SPANS:
        toks = all_openings(family, prompts); sis = [i for i, s in enumerate(ids) if FAM.get(s) == family]
        for t in S.T:
            v = "rc" if any(k[0] == t for k in toks["rc"]) else ("flat" if not toks["rc"] and any(k[0] == t for k in toks["flat"]) else "cc")
            for ci, cap in enumerate(S.CAPS):
                for K in Ks:
                    rows = [(p, tuple(ti[:K])) for (tt, c, p), ti in toks[v].items() if tt == t and c == cap and len(ti) >= K]
                    if len(rows) < 20: continue
                    cnt = collections.Counter(o for _, o in rows); n = sum(cnt.values())
                    H = -sum(k / n * math.log(k / n) for k in cnt.values())
                    pidx = np.array([p for p, _ in rows])
                    X = A[v][np.array(sis)][:, S.T.index(t), ci][:, pidx, :K].sum(-1)          # students x prompts
                    for row, si in zip(X, sis):
                        ok = np.isfinite(row)
                        if ok.sum() >= 20: D[K].setdefault(ids[si], {})[f"{t}/{cap}"] = dict(d=-float(row[ok].mean()) - H, H=H, n=int(ok.sum()), channel=v)
    return D

if __name__ == "__main__":
    sys.path.insert(0, f"{P}/agents/IdentLeak"); import merge as M
    wb = json.load(open(f"{P}/results/Main/world_best.json"))
    KEY = {k.split("/")[-1][:6]: {c: set(ts) for c, ts in v["key"].items()} for k, v in wb.items()}
    DD = distances()
    json.dump(DD[2], open(f"{P}/results/Opening/kl.json", "w"))
    import random
    for K, D in DD.items():
        res = collections.Counter()
        for s, d in D.items():
            if s not in KEY: continue
            for t in S.T:
                cells = [c for c in S.CAPS if t in KEY[s].get(c, ())]
                if not cells or len(cells) == 4 or not all(f"{t}/{c}" in d for c in S.CAPS): continue
                best = min(S.CAPS, key=lambda c: d[f"{t}/{c}"]["d"]); res[(t, M.ROSTER[s][1], best in cells)] += 1
        print(f"K={K} smallest-distance capability is in key:  " + "  ".join(f"{t} pub {res[(t,'public',True)]}/{res[(t,'public',True)]+res[(t,'public',False)]} priv {res[(t,'private',True)]}/{res[(t,'private',True)]+res[(t,'private',False)]}" for t in S.T if res[(t,'private',True)]+res[(t,'private',False)]))
        pos = [d[k]["d"] for s, d in D.items() if s in KEY for k in d if k.split("/")[0] in KEY[s].get(k.split("/")[1], ())]
        neg = [d[k]["d"] for s, d in D.items() if s in KEY for k in d if k.split("/")[0] not in KEY[s].get(k.split("/")[1], ())]
        random.seed(0); sn = random.sample(neg, 400)
        auc = sum((p < q) for p in pos for q in sn) / (len(pos) * len(sn))
        print(f"      all cells: AUC {auc:.3f} (in key n={len(pos)}, median d {np.median(pos):.2f}, 90th pct {np.percentile(pos, 90):.2f}; not in key n={len(neg)}, median {np.median(neg):.2f}, 10th pct {np.percentile(neg, 10):.2f})")
