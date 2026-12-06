"""M4: teacher share inside one capability in G12 = ratio of stage doses. Doses from step norms (square-root law:
tokens ∝ step²) on upper-half 2-D tensors of results/Superpose/g12_gram.npz, and, when results/DoseLab/ exists, DoseLab leave-one-stage-out per-stream doses (primary).
Hub total dose 1000 Mtok (4 streams x 250, key); IF share of the hub taken as 0.25 (key) and, as a weights-only
variant, from M1 (shares.csv, leave-stream-out)."""
import csv, json, os
import numpy as np
P = "/home/ubuntu/studies/weight-genealogy-20261205"
z = np.load(f"{P}/results/Superpose/g12_gram.npz")
ck = [c[:6] for c in z["ckpts"]]
mod, lay = z["module"], z["layer"]
L = lay.max() + 1
sel = np.isin(mod, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]) & (lay >= L // 2)
G = z["gram"][sel].sum(0); n0 = np.sqrt(z["norm2"][sel, 0].sum())
def step(a, b):
    i, j = ck.index(a), ck.index(b)
    return np.sqrt(G[i, i] + G[j, j] - 2 * G[i, j]) / n0
sh = {r["stage"]: r for r in csv.DictReader(open(f"{P}/results/MixLab/shares.csv")) if r["mode"] == "lostream"}
pub = {k[8:14] for k, v in json.load(open(f"{P}/data/challenge.json"))["students"].items() if v["split"] == "public"}
exec(__import__("pathlib").Path(__file__).with_name("_private_m4.py").read_text())  # private-split labels, published after the deadline
rows = []
for hub, ch, t2, dose2 in CASES:
    n1, n2 = step("1332fa", hub), step(hub, ch)
    pred2 = 1000 * (n2 / n1) ** 2
    if_hub_m1 = 1000 * float(sh[f"G12:1332fa>{hub}"]["share_IF"])
    true_share = dose2 / (dose2 + 250)
    for variant, d1 in (("hubIF=250(key)", 250.0), ("hubIF=1000*M1share", if_hub_m1)):
        p = pred2 / (pred2 + d1)
        rows.append({"student": ch, "label": "exact" if ch in pub else "inferred", "hub": hub, "second_teacher": t2,
                     "dose_source": "sqrt law on Gram step norms (secondary)", "variant": variant,
                     "hub_relstep": round(n1, 5), "stage_relstep": round(n2, 5), "pred_dose2_Mtok": round(pred2, 1),
                     "true_dose2_Mtok": dose2, "hub_IF_dose_used": round(d1, 1), "pred_share_second": round(p, 3),
                     "true_share_second": round(true_share, 3), "abs_err": round(abs(p - true_share), 3)})
# DoseLab leave-one-stage-out per-stream predictions (best estimator column), primary when present
DL = f"{P}/results/DoseLab/loso_predictions.csv"
if os.path.exists(DL):
    pr = {(r["parent"], r["child"]): r for r in csv.DictReader(open(DL))}
    best = [c for c in next(iter(pr.values())) if c.startswith("best")][0]
    for hub, ch, t2, dose2 in CASES:
        d1 = float(pr[("1332fa", hub)][best]); d2 = float(pr[(hub, ch)][best])
        true_share = dose2 / (dose2 + 250); p = d2 / (d2 + d1)
        rows.insert(0, {"student": ch, "label": "exact" if ch in pub else "inferred", "hub": hub, "second_teacher": t2,
                        "dose_source": f"DoseLab loso_predictions.csv {best}", "variant": "per-stream doses, both stages",
                        "hub_relstep": "", "stage_relstep": "", "pred_dose2_Mtok": round(d2, 1), "true_dose2_Mtok": dose2,
                        "hub_IF_dose_used": round(d1, 1), "pred_share_second": round(p, 3),
                        "true_share_second": round(true_share, 3), "abs_err": round(abs(p - true_share), 3)})
with open(f"{P}/results/MixLab/share_within_capability.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
