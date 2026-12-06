"""DoseLab step 1: stage feature table from existing Gram and row-change arrays (numpy only, no model passes).

Output: results/DoseLab/stage_features.csv (one row per stage of stages_best.json, plus the 8 G12 first saves
and the cumulative D5 chain rows, flagged by `kind`).
"""
import json
import re

import numpy as np
import pandas as pd

P = "/home/ubuntu/studies/weight-genealogy-20261205"
OUT = P + "/results/DoseLab"
PUBLIC = {"378bfb", "d0f25b", "d3b383", "fc7a68", "fe289b", "397bf0", "5ea7dc", "1332fa", "f1321c"}
UNTIED = {"O21", "L70", "A9"}
ROOT = {"gpt-oss-20b": "O21", "Llama-3.1-70B-Instruct": "L70"}
FIRST_SAVE = {  # second save -> first save (G12, non-challenge intermediates)
    "5ba3ff": "7a7632", "81ae97": "ab8c9a", "a39835": "910f15", "378bfb": "a94957",
    "e1242b": "b46506", "fa705e": "cb47cd", "b38a45": "1b0600", "d0f25b": "9082a3"}


def runtype(s):
    r, fam, c = s["run"], s["family"], s["child"]
    if r == "from base":
        return "from_base"
    if r in ("same run continued", "restart or continuation"):
        return "continue"  # Trees/Dither flip test: the second tool-call stage continues the first
    if r == "?" and fam == "A9":
        return "continue"  # one mixture run saved at 50/100/250 (stages_best note: cumulative dose)
    return "fresh"  # restart, restart from stored parent, whole two-save run from the hub, O21 '?'


def label(s):
    """(per-stream increment Mtok, n_streams, total increment) or Nones for unlisted stages."""
    st = s["streams"]
    if st[0][2] is None:
        return None, len(st), None
    if s["family"] == "A9" and s["child"] in ("7bfc48", "627607"):
        inc = {"7bfc48": 50.0, "627607": 150.0}[s["child"]]
    else:
        inc = float(st[0][2])
    return inc, len(st), inc * len(st)


def capability(s):
    caps = {x[1] for x in s["streams"]}
    return caps.pop() if len(caps) == 1 else "mix"


# ---------- Gram access ----------
class TreesGram:
    def __init__(self, fam, root):
        z = np.load(f"{P}/results/Trees/gram_{fam}{'_root' if root else ''}.npz")
        self.G, self.NE, self.numel = z["G"], z["NE"], z["numel"].astype(float)
        self.names = [str(n) for n in z["names"]]
        self.order = [str(o) for o in z["order"]]
        self.ref = int(z["ref"])
        self.idx = {("root" if o.startswith("pub:") else o[:6]): i for i, o in enumerate(self.order)}

    def coef(self, a):
        c = np.zeros(len(self.order))
        c[self.ref] = 1
        i = self.idx[a]
        if i != self.ref:
            c[i] += 1
        return c

    def sq(self, c, mask):  # per masked tensor ||sum_i c_i X_i||^2
        return np.einsum("i,tij,j->t", c, self.G[mask], c)

    def step2(self, a, b, mask):
        return self.sq(self.coef(b) - self.coef(a), mask)

    def norm2(self, a, mask):
        return self.sq(self.coef(a), mask)

    def ne(self, a, b, mask):
        return float(self.NE[mask][:, self.idx[a], self.idx[b]].sum()), float(self.numel[mask].sum())

    def masks(self):
        lay = np.array([int(m.group(1)) if (m := re.search(r"layers\.(\d+)\.", n)) else -1 for n in self.names])
        L = lay.max() + 1
        mat = (self.numel >= 1e6) & (lay >= 0)  # every >=2-D weight inside a layer (norms/biases/scalars < 1e6)
        return {"up2d": mat & (lay >= L // 2), "embed": np.array([n == "model.embed_tokens.weight" for n in self.names])}


class G12Gram:
    def __init__(self):
        z = np.load(f"{P}/results/Superpose/g12_gram.npz")
        self.g, self.n2, self.nc = z["gram"], z["norm2"], z["nchanged"]
        self.numel = z["n_elem"].astype(float)
        self.idx = {str(c)[:6]: i for i, c in enumerate(z["ckpts"])}
        lay, mod = z["layer"], z["module"]
        mat = np.isin(mod, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        self._m = {"up2d": mat & (lay >= 24), "embed": mod == "embed"}

    def masks(self):
        return self._m

    def step2(self, a, b, m):
        i, j = self.idx[a], self.idx[b]
        g = self.g[m]
        return g[:, i, i] + g[:, j, j] - 2 * g[:, i, j]

    def norm2(self, a, m):
        return self.n2[m][:, self.idx[a]]

    def ne(self, a, b, m):
        return float(self.nc[m][:, self.idx[a], self.idx[b]].sum()), float(self.numel[m].sum())


def rel(G, a, b, m):
    """relative step: equal weight per tensor sqrt(mean_t ||dW_t||^2/||W_a,t||^2) (Trees convention), and pooled."""
    s, n = G.step2(a, b, m), G.norm2(a, m)
    return float(np.sqrt(np.mean(s / n))), float(np.sqrt(s.sum() / n.sum()))


GRAMS = {"G12": G12Gram(), "G31": TreesGram("G31", False), "O21": TreesGram("O21", True),
         "L70": TreesGram("L70", True), "A9": TreesGram("A9", False)}

# ---------- row arrays ----------
SR = np.load(f"{P}/results/Main/stage_rows.npz")
SR_IDX = {str(s): i for i, s in enumerate(SR["stages"])}
SM = dict(np.load(f"{P}/results/Main/small_rows.npz"))
SM.update(np.load(f"{P}/results/Main/base_rows.npz"))


def rows(fam, a, b):
    """bool moved-row vector and per-row L2 of the input embedding change, or None."""
    if fam in ("G12", "G31"):
        k = f"{fam}:{a}>{b}"
        if k not in SR_IDX:
            return None, None
        i = SR_IDX[k]
        return SR["nch"][i] > 0, SR["l2"][i].astype(float)
    k = f"{fam}:in:{'base' if a == 'root' else a}>{b}"
    if k + ":nch" not in SM:
        return None, None
    return SM[k + ":nch"] > 0, SM[k + ":l2"].astype(float)


def steps(G, a, b):
    m = G.masks()
    d1, d1p = rel(G, a, b, m["up2d"])
    return {"D1_rel_step_up2d": d1, "D1_pooled_up2d": d1p, "D2_rel_step_embed": rel(G, a, b, m["embed"])[0]}


def feats(fam, a, b):
    G = GRAMS[fam]
    m = G.masks()
    d = steps(G, a, b)
    ne, n = G.ne(a, b, m["up2d"])
    d["D3_frac_changed_up2d"] = ne / n
    mv, l2 = rows(fam, a, b)
    d["D4_rows_moved"] = float(mv.sum()) if mv is not None else np.nan
    d["vocab"] = len(mv) if mv is not None else np.nan
    return d, mv


stages = json.load(open(f"{P}/results/Main/stages_best.json"))
recs, moved = [], {}
for s in stages:
    fam = s["family"]
    a = "root" if s["parent"] in ROOT else s["parent"]
    b = s["child"]
    d, mv = feats(fam, a, b)
    moved[(fam, b)] = (a, mv)
    inc, ns, tot = label(s)
    recs.append(dict(kind="stage", family=fam, parent=s["parent"], child=b, runtype=runtype(s),
                     capability=capability(s), teachers="+".join(sorted({x[0] for x in s["streams"]})),
                     n_streams=ns, label_per_stream_Mtok=inc, label_total_Mtok=tot,
                     label_tier=("none (unlisted)" if inc is None else
                                 ("public-key" if b in PUBLIC else "inferred")),
                     run_note=s["run"], **d))

# D4 new rows: rows moved by this stage not moved by any earlier stage on its path (untied families only)
for r in recs:
    if r["family"] not in UNTIED:
        r["D4_new_rows"] = np.nan
        continue
    fam, node = r["family"], r["child"]
    a, mv = moved[(fam, node)]
    seen = np.zeros_like(mv)
    cur = a
    n_earlier = 0
    while (fam, cur) in moved:
        pa, pm = moved[(fam, cur)]
        seen |= pm
        n_earlier += 1
        cur = pa
    r["D4_new_rows"] = float((mv & ~seen).sum())
    r["D4_new_rows_n_earlier_stages"] = n_earlier

# G12 first saves (hub > first save) and D5 cumulative quantities
parent_of = {s["child"]: s["parent"] for s in stages}
for second, first in FIRST_SAVE.items():
    hub = parent_of[second]
    s = next(x for x in stages if x["child"] == second)
    d, mv = feats("G12", hub, first)
    d2, mv2 = feats("G12", hub, second)
    recs.append(dict(kind="g12_first_save", family="G12", parent=hub, child=first, runtype="fresh",
                     capability=capability(s), teachers=s["streams"][0][0], n_streams=1,
                     label_per_stream_Mtok=None, label_total_Mtok=None, label_tier="none (non-challenge save)",
                     run_note=f"first save of run {hub}>{second} ({s['streams'][0][2]} M at second save)",
                     D5_second_save=second, D5_norm_ratio=d2["D1_rel_step_up2d"] / d["D1_rel_step_up2d"],
                     D5_embed_ratio=d2["D2_rel_step_embed"] / d["D2_rel_step_embed"],
                     D5_rows_ratio=d2["D4_rows_moved"] / d["D4_rows_moved"], **d))

# D5 chains: A9 one run (cumulative from de732c); null runs with two saves (cumulative from the restart point)
A9 = GRAMS["A9"]
cum_rows = np.zeros_like(moved[("A9", "9bce30")][1])
for node, cumdose in (("9bce30", 50), ("7bfc48", 100), ("627607", 250)):
    cum_rows |= moved[("A9", node)][1]
    recs.append(dict(kind="d5_chain", family="A9", parent="de732c", child=node, runtype="cumulative",
                     capability="mix", n_streams=4, label_per_stream_Mtok=cumdose, label_total_Mtok=4 * cumdose,
                     label_tier="inferred", run_note="cumulative from de732c (one run, three saves)",
                     **steps(A9, "de732c", node), D4_rows_moved=float(cum_rows.sum()), vocab=len(cum_rows)))
for fam, r0, s1, s2 in (("G31", "f1a05b", "d3b383", "379dbc"), ("G31", "13b7fe", "7713b7", "bf24be"),
                        ("O21", "5ea7dc", "397bf0", "466465")):
    G = GRAMS[fam]
    c1 = moved[(fam, s1)][1]
    c2 = c1 | moved[(fam, s2)][1]
    for node, cr in ((s1, c1), (s2, c2)):
        recs.append(dict(kind="d5_chain", family=fam, parent=r0, child=node, runtype="cumulative",
                         capability="agentic", n_streams=1, label_tier="none (unlisted)",
                         run_note=f"null tool-call run, cumulative from {r0}",
                         **steps(G, r0, node), D4_rows_moved=float(cr.sum()), vocab=len(cr)))

df = pd.DataFrame(recs)
df.to_csv(f"{OUT}/stage_features.csv", index=False)
pd.set_option("display.width", 250)
print(df[["kind", "family", "parent", "child", "runtype", "label_total_Mtok", "label_tier", "D1_rel_step_up2d",
          "D1_pooled_up2d", "D2_rel_step_embed", "D3_frac_changed_up2d", "D4_rows_moved", "D4_new_rows"]].to_string())
