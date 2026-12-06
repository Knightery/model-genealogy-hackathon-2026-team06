import sys; sys.path.insert(0, "/home/ubuntu/studies/weight-genealogy-20261205/agents/DriftDiffusion")
from dd import *
F = {f: Fam(f) for f in ["G12", "G31", "O21", "L70", "A9"]}
st = stages()
def absmsd(X, e, band):
    """pooled mean squared displacement per coordinate (absolute units), and mean over tensors of per-tensor MSD"""
    S = X.band(band); a, b = X.idx[e[0]], X.idx[e[1]]
    d2 = X.G[S, a, a] + X.G[S, b, b] - 2 * X.G[S, a, b]
    return d2.sum() / X.numel[S].sum(), np.mean(d2 / X.numel[S]), np.exp(np.mean(np.log(d2 / X.numel[S])))
for f, X in F.items():
    S = X.band("all")
    w = X.base2[S] / X.numel[S]
    print(f, "w_rms per tensor: median %.4f min %.4f max %.4f" % (np.sqrt(np.median(w)), np.sqrt(w.min()), np.sqrt(w.max())))
print("fam edge tok | rel r2/Mtok (all, q0) | abs MSD/Mtok pooled(all) meanT(all) geo(all) | q0 pooled | lower pooled")
for s in st:
    X = F[s["family"]]; e = (s["parent"], s["child"])
    tok = sum(x[2] for x in s["streams"]) if s["streams"][0][2] is not None else None
    if s["family"] == "A9" and s["child"] in ("7bfc48", "627607"):
        tok = {"7bfc48": 200, "627607": 600}[s["child"]]
    if tok is None: continue
    A = absmsd(X, e, "all"); Q = absmsd(X, e, "q0"); L = absmsd(X, e, "lower")
    print(f"{s['family']} {e[0][:6]}>{e[1][:6]} {tok:7.1f} | {X.r2(e)/tok:.2e} {X.r2(e,'q0')/tok:.2e} | {A[0]/tok:.3e} {A[1]/tok:.3e} {A[2]/tok:.3e} | {Q[0]/tok:.3e} | {L[0]/tok:.3e} | {s['run'][:12]} {'+'.join(sorted(set(x[0] for x in s['streams'])))} {s['streams'][0][1] if len(s['streams'])==1 else 'mix'}")
