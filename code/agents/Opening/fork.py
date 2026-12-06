"""Forks: where teachers that open their reasoning the same way part company.

A FORK for teacher t = (opening tokens so far, next token) such that
  - at least MIN_N of t's texts take that next token there,
  - t accounts for at least PURITY of all teacher texts (all capabilities pooled) that take it there,
  - other teachers also reach that point (at least MIN_SHARED of their texts start with the same tokens).
Chosen from teacher text only.  The first reasoning token is never scored.
Feature (one student alone, its own reasoning channel): mean log P(next token | opening so far) over the prompts of
one capability where teacher texts supply that opening (one value per prompt), read from FwdGain's per-token files.
Families without a reasoning channel (Llama-70B) get no feature.
"""
import collections, json, os, sys
import numpy as np
P = os.path.expanduser("~/studies/weight-genealogy-20261205")
sys.path.insert(0, f"{P}/agents/Opening"); import sig as S
MIN_N, PURITY, MIN_SHARED, MAX_J = 8, 0.8, 8, 4

def forks(tok):
    start = collections.defaultdict(collections.Counter)     # prefix tuple -> teacher -> n (all capabilities)
    for (t, c, p), ids in tok.items():
        for j in range(1, MAX_J + 2):
            if len(ids) >= j: start[tuple(ids[:j])][t] += 1
    out = []
    for pre, cn in start.items():
        if len(pre) < 2: continue
        for t, n in cn.items():
            shared = sum(v for tt, v in start[pre[:-1]].items() if tt != t)
            if n >= MIN_N and n / sum(cn.values()) >= PURITY and shared >= MIN_SHARED:
                out.append(dict(teacher=t, prefix=pre[:-1], token=pre[-1], n=n, purity=n / sum(cn.values()), shared=shared))
    return out

def main():
    Z = np.load(f"{P}/results/Opening/early.npz"); ids = list(Z["ids"]); prompts = json.loads(str(Z["prompts"][0])); FAM = S.family_of()
    from tokenizers import Tokenizer
    res = {"forks": {}, "feat": {}}
    for family in S.SPANS:
        tok = S.openings(family, prompts)
        if not tok["rc"]: continue                            # no reasoning channel
        tk = Tokenizer.from_file(f"{P}/results/FwdGain/tok/{S.SPANS[family]}/tokenizer.json")
        A = Z["rc"]; fk = forks(tok["rc"]); res["forks"][family] = []
        for f in fk:
            j = len(f["prefix"]); name = f"{f['teacher']}|{tk.decode(list(f['prefix']))}|{tk.decode([f['token']])}"
            # every teacher text (any teacher) with this opening gives the same context: one value per (cap, prompt)
            where = collections.defaultdict(dict)
            for (t, c, p), ti in tok["rc"].items():
                if len(ti) > j and tuple(ti[:j]) == f["prefix"] and ti[j] == f["token"]: where[c][p] = t
            res["forks"][family].append(dict(name=name, n=f["n"], purity=round(f["purity"], 2), shared=f["shared"], prompts={c: len(v) for c, v in where.items()}))
            for si, s in enumerate(ids):
                if FAM.get(s) != family: continue
                for c, d in where.items():
                    v = [float(A[si, S.T.index(t), S.CAPS.index(c), p, j]) for p, t in d.items()]
                    v = [x for x in v if np.isfinite(x)]
                    if len(v) >= 5: res["feat"].setdefault(s, {})[f"{name}@{c}"] = dict(lp=float(np.mean(v)), n=len(v))
    json.dump(res, open(f"{P}/results/Opening/fork.json", "w"))
    return res

if __name__ == "__main__":
    res = main()
    for fam, fk in res["forks"].items():
        print(f"### {fam}: {len(fk)} forks")
        for f in sorted(fk, key=lambda f: f["name"]): print("   ", f)
