"""Solo E1, E2 on untied families (O21, L70, A9); truth T1 (O21 majority) / T2 (L70, A9 any-sibling).
Truth uses all members; estimators see only the one student's embed_tokens and lm_head."""
import sys, json, time
sys.path.insert(0, "/home/team06/wg/agents/Solo")
import numpy as np, torch, sl
from scipy.ndimage import median_filter

torch.manual_seed(0)
rng = np.random.default_rng(0)
NAMES = ("model.embed_tokens.weight", "lm_head.weight")
NULL = 200


def bits(repo, n, V):
    dt, mm = sl.raw(repo, n)
    assert dt == "BF16"
    return torch.from_numpy(np.asarray(mm[:V]).view(np.int16)).cuda()


def f32(b):
    return b.view(torch.bfloat16).float()


def runmed(x):
    return x - median_filter(x, size=2001, mode="nearest")


def e1(Ein, Eout):
    X = Ein.double(); Y = Eout.double()
    G = X.T @ X
    lam = 1e-3 * torch.trace(G) / G.shape[0]
    M = torch.linalg.solve(G + lam * torch.eye(G.shape[0], device="cuda", dtype=torch.float64), X.T @ Y)
    R = (Y - X @ M).norm(dim=1) / Y.norm(dim=1).clamp(min=1e-30)
    return R.cpu().numpy()


def e2(Ein, Eout):
    r = torch.log(Eout.double().norm(dim=1).clamp(min=1e-30) / Ein.double().norm(dim=1).clamp(min=1e-30))
    return runmed(r.cpu().numpy())


def score_family(scores, labels):
    """mean AUC over students; null: labels shuffled within student, 200 draws."""
    a = [sl.auc(s, l) for s, l in zip(scores, labels)]
    nulls = np.zeros(NULL)
    for s, l in zip(scores, labels):
        for k in range(NULL):
            nulls[k] += sl.auc(s, rng.permutation(l)) / len(scores)
    return dict(metric="AUC (mean over students)", value=float(np.mean(a)), per_student=a,
                null_mean=float(nulls.mean()), null_sd=float(nulls.std()), n=len(scores))


out = {}
raw = {}
for fam in ["O21", "L70", "A9"]:
    t0 = time.time()
    mem = list(sl.FAM[fam]["members"])  # A9: the 4 students; control de732c excluded (spec: 4 members)
    shp = [sl.raw(mem[0], n)[1].shape for n in NAMES]
    V = min(s[0] for s in shp)  # A9: embed 266752 rows, lm_head 131072 -> first 131072 tokens
    lab = {m: np.zeros(V, bool) for m in mem}
    labt = {}
    for n in NAMES:
        B = [bits(m, n, V) for m in mem]
        for i, m in enumerate(mem):
            if fam == "O21":
                eq = sum((B[i] == B[j]).int() for j in range(len(mem)) if j != i)
                ch = (eq < 2).any(1)          # element not in a 3-of-5 majority
            else:
                ch = torch.zeros(V, dtype=torch.bool, device="cuda")
                for j in range(len(mem)):
                    if j != i:
                        ch |= (B[i] != B[j]).any(1)
            c = ch.cpu().numpy()
            labt[(m, n)] = int(c.sum())
            lab[m] |= c
            del ch
        del B; torch.cuda.empty_cache()
    sc = {"E1": {}, "E2": {}}
    for m in mem:
        Ein = f32(bits(m, NAMES[0], V)); Eout = f32(bits(m, NAMES[1], V))
        sc["E1"][m] = e1(Ein, Eout); sc["E2"][m] = e2(Ein, Eout)
        del Ein, Eout; torch.cuda.empty_cache()
    raw[fam] = dict(V=V, pos={m[:6]: int(lab[m].sum()) for m in mem},
                    pos_by_tensor={f"{m[:6]}|{n}": v for (m, n), v in labt.items()})
    usable = [m for m in mem if 0 < lab[m].sum() < V]
    for e in ("E1", "E2"):
        r = score_family([sc[e][m] for m in usable], [lab[m] for m in usable])
        r.update(truth="T1" if fam == "O21" else "T2", students=[m[:6] for m in usable],
                 positives={m[:6]: int(lab[m].sum()) for m in mem}, tokens=V)
        out[f"{e}|{fam}"] = r
        print(e, fam, json.dumps({k: v for k, v in r.items() if k != "per_student"}), flush=True)
    np.savez_compressed(f"{sl.OUT}/untied_{fam}.npz", **{f"{e}_{m[:6]}": sc[e][m] for e in sc for m in mem},
                        **{f"T_{m[:6]}": lab[m] for m in mem})
    print(fam, "done", time.time() - t0, flush=True)

# A9 untested prediction only if an estimator reaches AUC >= 0.70 on T1 (O21)
hit = [e for e in ("E1", "E2") if out[f"{e}|O21"]["value"] >= 0.70]
pred = {"condition_met": bool(hit), "estimators": hit}
if hit:
    from tokenizers import Tokenizer
    tp = None
    for m in [sl.CONTROLS.get("A9")] + list(sl.FAM["A9"]["members"]):
        if m and sl.tokenizer_path(m):
            tp = sl.tokenizer_path(m); break
    tok = Tokenizer.from_file(tp)
    z = np.load(f"{sl.OUT}/untied_A9.npz")
    pred["label"] = "untested prediction"
    pred["tokenizer"] = tp
    for e in hit:
        for m in sl.FAM["A9"]["members"]:
            s = z[f"{e}_{m[:6]}"]
            top = np.argsort(-s)[:50]
            pred[f"{e}|{m[:6]}"] = [[int(t), tok.id_to_token(int(t)), tok.decode([int(t)]), float(s[t])] for t in top]
sl.dump(dict(rows=out, truth=raw, a9_prediction=pred), "untied.json")
print("hit", hit)
