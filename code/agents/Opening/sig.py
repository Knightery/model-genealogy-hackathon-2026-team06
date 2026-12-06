"""Signature openings: does a student complete a teacher's habitual way of starting its reasoning?

A teacher's SIGNATURE for a capability = an opening (first j+1 reasoning tokens, j >= 1) that at least MIN_N of its
60 texts share and that no other teacher's text for that capability starts with; j is the first position where
that happens (the token where this teacher leaves the openings it shares with others).  Chosen from teacher
text only; no student is involved.
Feature (one student alone): mean log-prob of the signature token given the tokens before it, in the student's
own reasoning channel on the same prompts (read from FwdGain's per-token files; the first token is never scored,
so a later stage that changed how the student ENTERS its reasoning does not hide the teacher).
"""
import collections, glob, gzip, json, os, sys
import numpy as np
P = os.path.expanduser("~/studies/weight-genealogy-20261205")
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]
SPANS = {"G12": "1332fa", "G31": "f1321c", "O21": "9e85d3", "A9": "de732c", "L70": "llama31_70b"}
MIN_N, MAX_J = 3, 6

def family_of():
    fam = json.load(open(f"{P}/data/families.json"))
    F = {m[:6]: f for f, v in fam.items() for m in v["split"]}
    for h in ['a94957', '9082a3', 'b46506', 'cb47cd', '1b0600', '7a7632', 'ab8c9a', '910f15']: F[h] = "G12"
    return F

def openings(family, prompts):
    """tok[variant][(t, cap, p)] = first reasoning token ids (channel markup skipped)."""
    out = {"rc": {}, "flat": {}}
    idx = {c: {pid: i for i, pid in enumerate(prompts[c])} for c in CAPS}
    for l in gzip.open(f"{P}/results/FwdGain/spans_{SPANS[family]}.jsonl.gz", "rt"):
        r = json.loads(l)
        if r["variant"] not in out: continue
        _, t, pid = r["text_id"].split(":", 2); cap = pid.split("-")[0]
        if t not in T or pid not in idx[cap]: continue
        ids = r["target_ids"] if isinstance(r["target_ids"], list) else json.loads(r["target_ids"])
        off = int(r.get("n_open") or 0) if r["variant"] == "rc" else 0
        out[r["variant"]][(t, cap, idx[cap][pid])] = ids[off:off + 24]
    return out

def signatures(tok):
    """{(t, cap): [(p, j, opening_tuple)]}: first position where the text leaves every other teacher's openings."""
    sig = collections.defaultdict(list)
    for cap in CAPS:
        count = collections.defaultdict(lambda: collections.Counter())      # opening tuple -> teacher -> n texts
        for (t, c, p), ids in tok.items():
            if c != cap: continue
            for j in range(1, MAX_J + 1):
                if len(ids) > j: count[tuple(ids[:j + 1])][t] += 1
        for (t, c, p), ids in tok.items():
            if c != cap: continue
            for j in range(1, MAX_J + 1):
                if len(ids) <= j: break
                cn = count[tuple(ids[:j + 1])]
                if len(cn) == 1:                                          # only this teacher starts this way
                    if cn[t] >= MIN_N: sig[(t, cap)].append((p, j, tuple(ids[:j + 1])))
                    break
    return sig

def main():
    Z = np.load(f"{P}/results/Opening/early.npz")
    ids = list(Z["ids"]); prompts = json.loads(str(Z["prompts"][0])); FAM = family_of()
    feat = {}; meta = {}
    for family in SPANS:
        tok = openings(family, prompts)
        variant = "rc" if tok["rc"] else "flat"
        sig = signatures(tok[variant]); A = Z[variant]
        try:
            from tokenizers import Tokenizer
            tk = Tokenizer.from_file(f"{P}/results/FwdGain/tok/{SPANS[family]}/tokenizer.json")
        except Exception:
            tk = None
        meta[family] = {"variant": variant, "signatures": {}}
        for (t, cap), rows in sorted(sig.items()):
            c = collections.Counter(o for _, _, o in rows)
            meta[family]["signatures"][f"{t}/{cap}"] = {"texts": len(rows), "openings": [(tk.decode(list(o[:-1])) + " |" + tk.decode([o[-1]]) if tk else str(o), n) for o, n in c.most_common(6)]}
        for si, s in enumerate(ids):
            if FAM.get(s) != family: continue
            feat[s] = {}
            for (t, cap), rows in sig.items():
                v = [A[si, T.index(t), CAPS.index(cap), p, j] for p, j, _ in rows]
                v = [float(x) for x in v if np.isfinite(x)]
                if len(v) >= MIN_N: feat[s][f"{t}/{cap}"] = {"lp": float(np.mean(v)), "n": len(v)}
    json.dump({"meta": meta, "feat": feat}, open(f"{P}/results/Opening/sig.json", "w"))
    return meta, feat

if __name__ == "__main__":
    meta, feat = main()
    for family in ("G12", "O21", "L70"):
        print(f"\n### {family} ({meta[family]['variant']}) signatures")
        for k, v in meta[family]["signatures"].items():
            if k.split("/")[1] in ("math", "reasoning"): print(f"  {k:20} texts {v['texts']:2}  {v['openings'][:4]}")
