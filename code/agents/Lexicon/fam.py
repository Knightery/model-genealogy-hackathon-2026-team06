"""Per-edge token reading for G31 / O21 / A9 / L70: top rows, category enrichment, special-token ranks,
changed-row vocabulary sets (untied input embeddings). Writes results/Lexicon/fam_<FAM>.json"""
import json, sys, numpy as np
import lexlib as L

EDGES = {  # parent>child from results/Trees/trees.json (19:50 UTC); O21/L70 roots = public bases (gptoss20b = openai/gpt-oss-20b, bit-identical to
    # the unsloth BF16 mirror Trees used on the rows checked); A9 root edge (public Apertus-V1.5 -> de732c) not available here
    "G31": ["f1321c>fc7a68", "f1321c>13b7fe", "13b7fe>7713b7", "7713b7>bf24be", "f1321c>f1a05b", "f1a05b>d3b383", "d3b383>379dbc"],
    "O21": ["gptoss20b>9e85d3", "9e85d3>d13727", "d13727>5ea7dc", "5ea7dc>397bf0", "397bf0>466465"],
    "A9": ["de732c>9bce30", "9bce30>7bfc48", "7bfc48>627607", "627607>f4d6b9"],
    "L70": ["llama31_70bI>9a2b75", "9a2b75>fb32c4", "fb32c4>fe289b"],
}


def run(fam):
    kinds = ["embed"] if fam == "G31" else ["embed", "lm_head"]
    toks, text, spec = L.vocab(fam)
    cat = L.categorize(fam)
    rep = {}
    for kind in kinds:
        fp = L.load_fp(fam, kind)
        V = min(len(text), fp[next(k for k in fp.files if ">" in k)].shape[1])
        live = np.zeros(V, bool)
        live[:V] = ~spec[:V]
        if fam == "A9":
            live[131072:] = False  # multimodal codebook rows of the input embedding
        idx = np.where(live)[0]
        R = {}
        for e in EDGES[fam]:
            a, b = e.split(">")
            if e not in fp.files:
                if f"{b}>{a}" in fp.files:
                    k, sign = f"{b}>{a}", -1
                else:
                    print("missing", e); continue
            else:
                k, sign = e, 1
            st = fp[k]
            l2, nchg = st[0][:V], st[1][:V]
            f = L.binpct(l2, fp[f"norm_{k.split('>')[0]}"][:V])
            top = idx[np.argsort(-l2[idx])][:40]
            sd = f[idx].std()
            z = {}
            for cn, m in cat.items():
                if cn == "special":
                    continue
                mi = np.where(m[:V] & live)[0]
                z[cn] = float((f[mi].mean() - f[idx].mean()) / (sd / np.sqrt(max(len(mi), 1)))) if len(mi) else None
            sp = np.where(spec[:V])[0]
            order = np.argsort(-l2)
            rank = np.empty(V, int); rank[order] = np.arange(V)
            sp_named = [i for i in sp if not any(s in toks[i] for s in ("reserved", "SPECIAL_", "<unused"))][:60]
            R[e] = dict(key=k, frac_rows_unchanged=float((nchg[idx] == 0).mean()), n_rows_changed=int((nchg[idx] > 0).sum()),
                        l2_q50=float(np.median(l2[idx])), top=L.show(fam, top, None, 40), cat_z=z,
                        special_rank={toks[i]: int(rank[i]) for i in sp_named if rank[i] < 5000})
        med = {cn: np.median([R[e]["cat_z"][cn] for e in R if R[e]["cat_z"][cn] is not None]) for cn in R[next(iter(R))]["cat_z"]}
        for e in R:
            R[e]["cat_z_minus_family_median"] = {cn: (None if v is None else round(v - med[cn], 1)) for cn, v in R[e]["cat_z"].items()}
        rep[kind] = R
        print(f"######## {fam} {kind}")
        for e, r in R.items():
            print(f"  {e:22s} unch {r['frac_rows_unchanged']:.3f} q50 {r['l2_q50']:.2e} | " +
                  " ".join(f"{cn[:5]}:{v:+.0f}" for cn, v in r["cat_z_minus_family_median"].items() if v is not None))
            print(f"      top: {r['top'][:500]}")
            if r["special_rank"]:
                print(f"      special<5000: {dict(sorted(r['special_rank'].items(), key=lambda x: x[1])[:12])}")
    json.dump(rep, open(f"{L.R}/fam_{fam}.json", "w"), indent=1)


if __name__ == "__main__":
    for fam in sys.argv[1:]:
        run(fam)
