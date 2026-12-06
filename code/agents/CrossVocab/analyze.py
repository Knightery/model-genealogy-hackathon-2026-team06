"""Tables 1, 2, 4, 5 of specs/VocabAlgebra.md from enrichment_<MODE>.csv and zcache_<MODE>.npz.
python analyze.py  -> results/CrossVocab/{validation.csv, validation_summary.json, enrichment.csv, unknowns.csv,
within_family.csv, new_rows.json, channel_rows.csv, names_auto.json}"""
import csv, json, os, sys
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata, norm

sys.path.insert(0, "/home/team06/wg/agents/Lexicon")
sys.path.insert(0, "/home/team06/wg/agents/CrossVocab")
import lexlib as L  # noqa: E402
from enrich import REFS, STAGES, fam_of  # noqa: E402

OUT = "/home/team06/wg/results/CrossVocab"
LEX = "/home/team06/wg/results/Lexicon"
MODES = [m for m in ("embed", "lm_head", "embed_l2", "lm_head_l2") if os.path.exists(f"{OUT}/enrichment_{m}.csv")]
KMAIN = 1000

GROUP = {"G12:hubC": "hubC", "G12:hubL": "hubL", "G12:X4a": "X4", "G12:X4b": "X4",
         "G31:f1321c>fc7a68": "G31", "G31:f1321c=>d3b383": "G31", "O21:base=>5ea7dc": "O21key",
         "O21:base=>397bf0": "O21key", "L70:base=>fe289b": "L70key"}
GSTREAMS = {g: REFS[r] for r, g in GROUP.items()}
STREAMS = sorted(set().union(*REFS.values()))
UNNAMED = {"T1(X1)": ["G12:X1a", "G12:X1b"], "T1(X2)": ["G12:X2a", "G12:X2b"], "T3(X3)": ["G12:X3a", "G12:X3b"]}
for s in STAGES["G12"]:
    if s.startswith("G12:L_"):
        UNNAMED["G12later:" + s[6:]] = [s]
UNKNOWN = [s for f in ("O21", "L70", "A9") for s in STAGES[f] if s not in REFS]
CAPS = ["reasoning", "math", "IF", "agentic"]


def load(mode):
    E = {}
    for r in csv.DictReader(open(f"{OUT}/enrichment_{mode}.csv")):
        E[(r["src"], r["tgt"], int(r["k"]))] = r
    return E


def sym(E, a, b, k):
    x, y = E.get((a, b, k)), E.get((b, a, k))
    if x is None or y is None:
        return None, None, None
    return float(x["z"]), float(y["z"]), (float(x["z"]) + float(y["z"])) / 2


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    r = rankdata(pos + neg)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def validation():
    rows, summ = [], {}
    refs = list(REFS)
    for mode in MODES:
        E = load(mode)
        for k in (200, 1000, 5000):
            pos, neg, posT, negT = [], [], [], []
            for i, a in enumerate(refs):
                for b in refs[i + 1:]:
                    if fam_of(a) == fam_of(b):
                        continue
                    f, bk, s = sym(E, a, b, k)
                    if s is None:
                        continue
                    shared = sorted(REFS[a] & REFS[b])
                    ta = {x.split("-")[0] for x in REFS[a]}; tb = {x.split("-")[0] for x in REFS[b]}
                    rows.append(dict(mode=mode, k=k, ref_a=a, ref_b=b, z_ab=f, z_ba=bk, score=s,
                                     shares_stream=int(bool(shared)), shared=";".join(shared),
                                     shares_teacher=int(bool(ta & tb))))
                    (pos if shared else neg).append(s)
                    (posT if ta & tb else negT).append(s)
            thr = max(neg) if neg else float("nan")
            summ[f"{mode}_k{k}"] = dict(
                auc_stream=auc(pos, neg), n_pos=len(pos), n_neg=len(neg),
                pos_above_max_neg=sum(p > thr for p in pos), pos_z_gt3=sum(p > 3 for p in pos),
                neg_z_gt3=sum(p > 3 for p in neg), mean_pos=float(np.mean(pos)), mean_neg=float(np.mean(neg)),
                sd_pos=float(np.std(pos)), sd_neg=float(np.std(neg)),
                auc_teacher=auc(posT, negT), n_pos_teacher=len(posT), n_neg_teacher=len(negT))
    with open(f"{OUT}/validation.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    json.dump(summ, open(f"{OUT}/validation_summary.json", "w"), indent=1)
    return summ


def merged_enrichment():
    with open(f"{OUT}/enrichment.csv", "w") as f:
        w = None
        for mode in MODES:
            for r in csv.DictReader(open(f"{OUT}/enrichment_{mode}.csv")):
                if w is None:
                    w = csv.DictWriter(f, fieldnames=list(r)); w.writeheader()
                w.writerow(r)


def within_family(mode):
    """same-family E(u->s) on all vocabulary rows, for untied families (stages not nested in each other)."""
    zc = np.load(f"{OUT}/zcache_{mode}.npz")
    rng = np.random.default_rng(1)
    rows = []
    for fam in ("O21", "L70", "A9"):
        names = list(STAGES[fam]); ab = zc[f"abar|{fam}"]
        dec = np.searchsorted(np.quantile(ab, np.linspace(0, 1, 11)[1:-1]), ab, side="right")
        bins = [np.flatnonzero(dec == j) for j in range(10)]
        P = {s: (rankdata(zc[f"{fam}|{s}"]) - 0.5) / len(ab) for s in names}
        for u in names:
            S = np.argsort(-zc[f"{fam}|{u}"])[:KMAIN]
            cnt = np.bincount(dec[S], minlength=10)
            null = np.stack([np.concatenate([rng.choice(bins[j], cnt[j], replace=False) for j in range(10) if cnt[j]])
                             for _ in range(200)])
            for s in names:
                if s == u:
                    continue
                e = P[s][S].mean(); ne = P[s][null].mean(1)
                rows.append(dict(mode=mode, fam=fam, src=u, tgt=s, k=KMAIN, E=e, null_mean=ne.mean(), null_sd=ne.std(),
                                 z=(e - ne.mean()) / ne.std()))
    return rows


def new_rows():
    """rows first touched in each edge of the untied chains (exact sets, input embedding), decoded."""
    fams = {"O21": ("gptoss20b", [("gptoss20b", "9e85d3"), ("9e85d3", "d13727")]),
            "L70": ("llama31_70bI", [("llama31_70bI", "9a2b75"), ("9a2b75", "fb32c4"), ("fb32c4", "fe289b")]),
            "A9": ("de732c", [("de732c", "9bce30"), ("9bce30", "7bfc48"), ("7bfc48", "627607"), ("627607", "f4d6b9")])}
    out = {}
    zc = np.load(f"{OUT}/zcache_embed.npz")
    for fam, (base, chain) in fams.items():
        fp = np.load(f"{LEX}/fp_{fam}_embed.npz")
        toks, text, spec = L.vocab(fam)

        def M(a, b):
            k = f"{a}>{b}" if f"{a}>{b}" in fp.files else f"{b}>{a}"
            return fp[k][1] > 0
        prev = None
        for a, b in chain:
            cur = M(base, b)
            new = cur if prev is None else cur & ~prev
            ids = np.flatnonzero(new)
            ename = [s for s in STAGES[fam] if STAGES[fam][s] == [(a, b)]][0]
            z = zc[f"{fam}|{ename}"]
            ids_t = ids[ids < len(z)]
            top = ids_t[np.argsort(-z[ids_t])][:60]
            out[f"{fam}:{a}>{b}"] = dict(n_new=int(new.sum()), n_cum=int(cur.sum()),
                                         top_new_by_z=[text[i] for i in top],
                                         random_new=[text[i] for i in np.random.default_rng(0).choice(ids_t, min(40, len(ids_t)), replace=False)] if len(ids_t) else [])
            prev = cur
    json.dump(out, open(f"{OUT}/new_rows.json", "w"), indent=1, ensure_ascii=False)
    return out


CHANNEL = {
    "O21": ["<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|return|>", "<|call|>", "<|constrain|>",
            "<|endoftext|>", "<|startoftext|>", "analysis", "commentary", "final", "Ġanalysis", "Ġcommentary",
            "Ġfinal", "assistant", "json", "functions"],
    "L70": ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|eom_id|>",
            "<|python_tag|>", "<|finetune_right_pad_id|>", "<|end_of_text|>", "assistant", "user", "system", "ipython",
            "think", "Ġthink", "analysis", "json"],
    "A9": None,  # all special ids 0..80 plus a few strings
}


def channel_rows():
    rows = []
    for mode in MODES:
        zc = np.load(f"{OUT}/zcache_{mode}.npz")
        kind = mode.split("_l2")[0]
        for fam in ("O21", "L70", "A9"):
            toks = L.vocab(fam)[0]
            fp = np.load(f"{LEX}/fp_{fam}_{kind}.npz")
            dim = {"O21": 2880, "L70": 8192, "A9": 4096}[fam]
            if CHANNEL[fam] is None:
                ids = list(range(0, 81)) + [toks.index(t) for t in ("assistant", "think", "json") if t in toks]
            else:
                ids = [toks.index(t) for t in CHANNEL[fam] if t in toks]
            for s in STAGES[fam]:
                z = zc[f"{fam}|{s}"]
                rk = len(z) - rankdata(z) + 1
                (a, b), = STAGES[fam][s]
                k = f"{a}>{b}" if f"{a}>{b}" in fp.files else f"{b}>{a}"
                l2, nc = fp[k][0][:len(z)], fp[k][1][:len(z)]
                l2pct = (rankdata(l2) - 0.5) / len(l2)
                for i in ids:
                    if i < len(z):
                        rows.append(dict(mode=mode, fam=fam, stage=s, token_id=i, token=toks[i], z=float(z[i]),
                                         rank=int(rk[i]), pct=float(1 - rk[i] / len(z)),
                                         frac_elems_changed=float(nc[i] / dim), l2=float(l2[i]), l2_pct=float(l2pct[i])))
    with open(f"{OUT}/channel_rows.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def cat_evidence(fam, s, zc, k=KMAIN):
    cat = CATS[fam]
    z = zc[f"{fam}|{s}"]
    S = np.argsort(-z)[:k]
    out = {}
    for c in ("math", "json_tool", "discourse", "if_format", "code"):
        m = cat[c][:len(z)]
        p = m.mean(); obs = m[S].mean()
        out[c] = float((obs - p) / np.sqrt(p * (1 - p) / k)) if 0 < p < 1 else 0.0
    toks, text, spec = L.vocab(fam)
    return out, [text[i] for i in S[:40]]


def names(summ):
    E = load("embed")
    v = summ[f"embed_k{KMAIN}"]
    mu1, mu0 = v["mean_pos"], v["mean_neg"]
    sd = max(1.0, float(np.sqrt((v["sd_pos"] ** 2 + v["sd_neg"] ** 2) / 2)))
    reliable = v["auc_stream"] >= 0.8
    zc = np.load(f"{OUT}/zcache_embed.npz")
    res = {"_meta": dict(validation_auc_embed_k1000=v["auc_stream"], reliable=bool(reliable), mu_pos=mu1, mu_neg=mu0,
                         sd=sd, note="single-stream likelihood over reference groups; 'unknown' = stream in no reference. "
                         "Predictions, not validated on private labels.")}
    clusters = {}
    for u in UNKNOWN:
        fu = fam_of(u)
        gz = defaultdict(list)
        for r, g in GROUP.items():
            if fam_of(r) == fu:
                continue
            _, _, s = sym(E, u, r, KMAIN)
            if s is not None:
                gz[g].append(s)
        gz = {g: float(np.mean(x)) for g, x in gz.items()}
        uz = {}
        for cl, ss in UNNAMED.items():
            vals = [sym(E, u, s, KMAIN)[2] for s in ss]
            vals = [x for x in vals if x is not None]
            if vals:
                uz[cl] = float(np.mean(vals))
        # single-stream log likelihoods
        ll = {}
        for st in STREAMS:
            ll[st] = sum(norm.logpdf(z, mu1 if st in GSTREAMS[g] else mu0, sd) for g, z in gz.items())
            if not any(st in GSTREAMS[g] for g in gz):
                ll[st] = -np.inf  # stream only in u's own family reference: not testable cross-family
        ll["unknown"] = sum(norm.logpdf(z, mu0, sd) for z in gz.values())
        mx = max(ll.values())
        w = {k_: np.exp(x - mx) for k_, x in ll.items()}
        tot = sum(w.values())
        post = {k_: float(x / tot) for k_, x in w.items()}
        teacher = defaultdict(float); capp = defaultdict(float)
        for st, p in post.items():
            if st == "unknown":
                teacher["unknown"] += p; capp["unknown"] += p
            else:
                t, c = st.split("-"); teacher[t] += p; capp[c] += p
        catz, top = cat_evidence(fu, u, zc)
        # capability from token categories (independent of teacher), softmax over z/5
        cmap = {"reasoning": catz["discourse"], "math": catz["math"], "IF": catz["if_format"], "agentic": catz["json_tool"]}
        cw = {c: np.exp(x / 5) for c, x in cmap.items()}; ct = sum(cw.values())
        cap_tok = {c: float(x / ct) for c, x in cw.items()}
        best_un = max(uz, key=uz.get) if uz else None
        best_ref = max(gz, key=gz.get) if gz else None
        cl = None
        if best_un and uz[best_un] >= max(3.0, mu1) and uz[best_un] > gz.get(best_ref, -9):
            cl = best_un
        elif max(teacher, key=teacher.get) != "unknown" and max(teacher.values()) >= 0.5:
            cl = "named:" + max(teacher, key=teacher.get)
        clusters[u] = cl
        res[u] = dict(family=fu, kind="composite(student vs base)" if "=>" in u else "edge",
                      stream_posterior=dict(sorted(post.items(), key=lambda x: -x[1])[:6]),
                      teacher_posterior=dict(sorted(teacher.items(), key=lambda x: -x[1])),
                      capability_posterior_streams=dict(sorted(capp.items(), key=lambda x: -x[1])),
                      capability_from_tokens=cap_tok, token_category_z=catz,
                      ref_group_z=gz, unnamed_g12_z=dict(sorted(uz.items(), key=lambda x: -x[1])[:6]),
                      teacher_cluster=cl, reliable=bool(reliable), evidence_rows=top)
    # unknown-unknown cross-family links (same unnamed stream), union-find
    par = {u: u for u in UNKNOWN}

    def find(x):
        while par[x] != x:
            x = par[x]
        return x
    links = []
    for i, a in enumerate(UNKNOWN):
        for b in UNKNOWN[i + 1:]:
            if fam_of(a) == fam_of(b):
                continue
            s = sym(E, a, b, KMAIN)[2]
            if s is not None and s >= max(3.0, mu1):
                links.append((a, b, s)); par[find(a)] = find(b)
    groups = defaultdict(list)
    for u in UNKNOWN:
        groups[find(u)].append(u)
    for u in UNKNOWN:
        g = groups[find(u)]
        res[u]["linked_unknowns"] = [x for x in g if x != u]
        if res[u]["teacher_cluster"] is None and len(g) > 1:
            res[u]["teacher_cluster"] = "U:" + "+".join(sorted(g))[:80]
        if res[u]["teacher_cluster"] is None:
            res[u]["teacher_cluster"] = "unique:" + u
    res["_meta"]["unknown_links"] = links
    json.dump(res, open(f"{OUT}/names_auto.json", "w"), indent=1, ensure_ascii=False)
    return res


CATS = {}

if __name__ == "__main__":
    for f in ("O21", "L70", "A9"):
        CATS[f] = L.categorize(f)
    summ = validation()
    print(json.dumps(summ, indent=0))
    merged_enrichment()
    wf = within_family("embed") + within_family("lm_head")
    with open(f"{OUT}/within_family.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(wf[0])); w.writeheader(); w.writerows(wf)
    nr = new_rows()
    print(json.dumps({k: (v["n_new"], v["top_new_by_z"][:25]) for k, v in nr.items()}, ensure_ascii=False))
    channel_rows()
    res = names(summ)
    for u in UNKNOWN:
        r = res[u]
        print(u, "teacher", {k: round(v, 2) for k, v in list(r["teacher_posterior"].items())[:3]},
              "streams", {k: round(v, 2) for k, v in list(r["stream_posterior"].items())[:3]},
              "refz", {k: round(v, 1) for k, v in r["ref_group_z"].items()},
              "unn", {k: round(v, 1) for k, v in list(r["unnamed_g12_z"].items())[:3]}, "cl", r["teacher_cluster"])
