"""Items 1 (schedule shapes vs the A9 chain), 3 (gpt-oss agentic step) and out-of-sample checks of the path law."""
import sys, json
sys.path.insert(0, "/home/ubuntu/studies/weight-genealogy-20261205/agents/DriftDiffusion")
from dd import *
OUT = P + "/results/DriftDiffusion"
F = {f: Fam(f) for f in ["G12", "G31", "O21", "L70", "A9"]}
ex = {}

# ---- A9 chain: segments of 1,1,3 token units. Straight drift + diffusion inside one run with a schedule:
#      N_i = a L_i^2 + c Q_i, X_ij = a L_i L_j, L_i = sum of lr over segment, Q_i = sum of lr^2 over segment.
X = F["A9"]; r = "de732c"; ch = ["9bce30", "7bfc48", "627607"]; seg = [(r, ch[0]), (ch[0], ch[1]), (ch[1], ch[2])]; ln = np.array([1.0, 1.0, 3.0])
A9 = {}
for b in ["all", "lower", "upper"]:
    Nn = np.array([X.r2(s, b) for s in seg]); X12, X13, X23 = X.ip(seg[0], seg[1], b), X.ip(seg[0], seg[2], b), X.ip(seg[1], seg[2], b)
    L = np.array([1.0, X23 / X13, X23 / X12]); aL1 = X12 * X13 / X23
    Q = Nn - aL1 * L ** 2
    cum = [X.r2((r, c), b) for c in ch]
    twoH = [np.log(cum[1] / cum[0]) / np.log(2), np.log(cum[2] / cum[0]) / np.log(5)]
    H12 = 0.5 * (1 + np.log2(1 + X12 / np.sqrt(Nn[0] * Nn[1])))    # stationary path: cos12 = 2^(2H-1) - 1
    A9[b] = dict(increment_norm2_ratio=list(Nn / Nn[0]), cos12=X12 / np.sqrt(Nn[0] * Nn[1]), cos13=X13 / np.sqrt(Nn[0] * Nn[2]), cos23=X23 / np.sqrt(Nn[1] * Nn[2]),
                 cumulative_ratio=[cum[1] / cum[0], cum[2] / cum[0]], cumulative_exponent_2H=twoH,
                 cross_terms_share_of_cumulative=float(2 * (X12 + X13 + X23) / cum[2]),
                 drift_share_first_segment=float(aL1 / Nn[0]),
                 mean_lr_per_token_by_segment=list(L / ln / L[0]), diffusion_per_token_by_segment=list(Q / ln / Q[0]),
                 cauchy_schwarz_check_Q_over_L2=list((Q / ln / Q[0]) / (L / ln / L[0]) ** 2),
                 H_from_cos12_if_stationary=float(H12))
    print("A9", b, json.dumps(A9[b], default=float))
# schedule shapes: mean lr and mean lr^2 on [0,.2],[.2,.4],[.4,1] relative to first segment
xs = np.linspace(0, 1, 100001)
shapes = {"constant": np.ones_like(xs), "linear_to_zero": 1 - xs, "cosine_to_zero": 0.5 * (1 + np.cos(np.pi * xs)), "linear_to_half": 1 - 0.5 * xs}
A9["schedule_predictions_one_run_saves_at_20_40_100pct"] = {}
for k, f in shapes.items():
    m = [f[(xs >= a) & (xs <= b)].mean() for a, b in [(0, .2), (.2, .4), (.4, 1)]]; q = [(f[(xs >= a) & (xs <= b)] ** 2).mean() for a, b in [(0, .2), (.2, .4), (.4, 1)]]
    cumq = [float((f[xs <= b] ** 2).sum() * (xs[1] - xs[0])) for b in (.2, .4, 1)]
    A9["schedule_predictions_one_run_saves_at_20_40_100pct"][k] = dict(mean_lr=[m[1] / m[0], m[2] / m[0]], mean_lr2=[q[1] / q[0], q[2] / q[0]], cumulative_diffusion_ratio=[cumq[1] / cumq[0], cumq[2] / cumq[0]])
    print("  schedule", k, "mean lr seg2,3 / seg1", np.round([m[1] / m[0], m[2] / m[0]], 2), "mean lr^2", np.round([q[1] / q[0], q[2] / q[0]], 2), "cumulative diffusion 100,250 / 50:", np.round([cumq[1] / cumq[0], cumq[2] / cumq[0]], 2))
ex["A9_chain"] = A9

# ---- embedding-to-matrix index: abs MSD of the input embedding / abs MSD of the 2-D layer tensors (untied families)
def msd(fam, e, S):
    X = F[fam]; a, b = X.idx[e[0]], X.idx[e[1]]
    d2 = X.G[S, a, a] + X.G[S, b, b] - 2 * X.G[S, a, b]
    return float(d2.sum() / X.numel[S].sum())
EM = []
for s in stages():
    fam = s["family"]; X = F[fam]; e = (s["parent"], s["child"])
    ie = np.array([n == "model.embed_tokens.weight" for n in X.names])
    m = msd(fam, e, X.band("all")); em = msd(fam, e, ie)
    EM.append(dict(family=fam, edge=f"{e[0][:6]}>{e[1][:6]}", stream=f"{s['streams'][0][0]} {s['streams'][0][1] if len(s['streams'])==1 else 'mix'}", msd_matrix=m, msd_embed=em, embed_over_matrix=em / m,
                   embed_flip=float(X.NE[ie, X.idx[e[0]], X.idx[e[1]]].sum() / X.numel[ie].sum())))
    if fam in ("O21", "L70", "A9"): print(f"EM {fam} {EM[-1]['edge']} {EM[-1]['stream']:20s} matrix {m:.3e} embed {em:.3e} ratio {em/m:.4f} embed flip {EM[-1]['embed_flip']:.4f}")
ex["embed_over_matrix"] = EM

# ---- item 3 numbers
tf = json.load(open(OUT + "/token_fit.json"))["summary"]["all"]
k = tf["capability_rate_MSD_per_Mtok"]; kord = tf["k_mix_without_agentic_excess"]
m = [q for q in tf["single_stream_rates"] if q["child"] == "5ea7dc"][0]["rate"] * 100
ex["item3_gpt_oss_d13727_5ea7dc"] = dict(msd=m, ordinary_rate_per_Mtok=kord, tokens_at_ordinary_rate_Mtok=m / kord, lr_multiple_if_100M_at_ordinary_text=float(np.sqrt(m / kord / 100)),
                                         agentic_rate_needed_by_G31_mixes=tf["agentic_rate_implied_by_mixes"]["G31"], agentic_rate_direct=k["agentic"])
print("item3", ex["item3_gpt_oss_d13727_5ea7dc"])

# ---- same unlisted stream from different parents (path law, cross-parent)
for fam, pairs in [("G31", [(("f1a05b", "d3b383"), ("13b7fe", "7713b7")), (("f1a05b", "379dbc"), ("13b7fe", "bf24be"))]),
                   ("G12", [(("5ba3ff", "c7d392"), ("81ae97", "9c7723")), (("5ba3ff", "c7d392"), ("e1242b", "db5bb7")), (("a39835", "038c3e"), ("b38a45", "c65c6a")), (("378bfb", "9870ba"), ("d0f25b", "3ebcc2"))])]:
    for e, f in pairs:
        print("unlisted", fam, e, f, "cos all/lower/upper", [round(F[fam].cos(e, f, b), 3) for b in ["all", "lower", "upper"]])
        ex.setdefault("unlisted_same_stream_cross_parent", []).append(dict(family=fam, e=e, f=f, cos={b: F[fam].cos(e, f, b) for b in ["all", "lower", "upper"]}))
# ---- G12 hubs: different teachers, same capabilities, same base, same tokens
ex["G12_hub_pair_cos"] = {b: F["G12"].cos(("1332fa", "c6777c"), ("1332fa", "7bb2db"), b) for b in BANDS}
print("G12 hubs cos", ex["G12_hub_pair_cos"])
json.dump(ex, open(OUT + "/extra_checks.json", "w"), indent=1, default=float)
