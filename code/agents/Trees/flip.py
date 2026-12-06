"""Restart-vs-continue test per edge (Dither's held-out spacing idea, re-implemented on raw bf16 words).

For edge parent p -> child c and tensor W: d = c - p exactly, h_e = spacing of the parent's binade e.
Calibrate the physical update distribution u on the finest binades of |p| (>=2% of elements and
>=128 values, e >= 1), where h << |u| and d ~ u.  Predict the changed-element rate on every coarser
binade with >= 2000 elements:
  rounded restart  (start exactly on the stored parent):  P(|u| >= h/2)
  continue         (uniform sub-cell phase, retained master): E[min(|u|/h, 1)]
and report the element-weighted mean absolute error in percentage points.
Also per edge: changed fraction in embed_tokens, lm_head, lower/upper third 2-D layers.
usage: python flip.py   (reads results/Trees/trees.json; writes results/Trees/flip_edges.json)"""
import glob
import json
import re
import time

import numpy as np
import torch

import wg
from gram import Control, PUBROOT, raw_member

dev = torch.device("cuda")
TJ = "/home/team06/wg/results/Trees/trees.json"
OUT = "/home/team06/wg/results/Trees/flip_edges.json"


def loader(fam):
    F = wg.families()[fam]
    ctrl = F.get("control")
    C = Control(ctrl) if ctrl else None
    P = Control(path=glob.glob(PUBROOT[fam] + "/snapshots/*")[0]) if fam in PUBROOT else None

    def get(node, name):
        if node.startswith("pub:"):
            return P.raw(name)
        if node == ctrl:
            return C.raw(name)
        return raw_member(node, name)
    return get


def pick_tensors(names, nlayers):
    """stratified 2-D sample: every module at 4 depths + embed + lm_head"""
    out = [n for n in names if n in ("model.embed_tokens.weight", "lm_head.weight")]
    depths = sorted(set([0, nlayers // 3, (2 * nlayers) // 3, nlayers - 1]))
    for n in names:
        m = re.match(r"model\.layers\.(\d+)\.(.*)", n)
        if m and int(m.group(1)) in depths and re.search(r"proj(\.weight)?$|router\.weight$", m.group(2)) and not n.endswith("bias"):
            out.append(n)
    return out


def edge_stats(p_bits, c_bits):
    p = p_bits.view(torch.bfloat16).float()
    c = c_bits.view(torch.bfloat16).float()
    d = (c - p).reshape(-1)
    e = ((p_bits.view(torch.int16).int() >> 7) & 255).reshape(-1)
    changed = d != 0
    cnt = torch.bincount(e, minlength=256).cpu().numpy()
    chg = torch.bincount(e, weights=changed.float(), minlength=256).cpu().numpy()
    N = d.numel()
    # fine binades
    acc, fine = 0, []
    for b in range(1, 256):
        if cnt[b] == 0:
            continue
        fine.append(b)
        acc += cnt[b]
        if acc >= max(0.02 * N, 128):
            break
    fmask = torch.zeros(256, dtype=torch.bool, device=dev)
    fmask[fine] = True
    u = d[fmask[e]].abs()
    res = []
    for b in range(max(fine) + 1, 256):
        if cnt[b] < 2000:
            continue
        h = 2.0 ** (b - 134)
        pr = float((u >= h / 2).float().mean())
        pc = float(torch.clamp(u / h, max=1.0).mean())
        res.append((int(cnt[b]), chg[b] / cnt[b], pr, pc))
    return res, float(changed.float().mean())


def main():
    T = json.load(open(TJ))
    out = {}
    for fam, v in T["families"].items():
        get = loader(fam)
        members = sorted(wg.families()[fam]["members"])
        names = wg.tensor_names(members[0])
        nl = 1 + max(int(m.group(1)) for n in names for m in [re.match(r"model\.layers\.(\d+)\.", n)] if m)
        sel = pick_tensors(names, nl)
        for e in v["edges"]:
            if e["rel_step"] == 0:
                continue
            t0 = time.time()
            rows, per = [], {}
            for n in sel:
                try:
                    pb = torch.from_numpy(np.asarray(get(e["parent"], n)).view(np.int16)).to(dev)
                    cb = torch.from_numpy(np.asarray(get(e["child"], n)).view(np.int16)).to(dev)
                except (KeyError, TypeError):
                    continue
                r, fr = edge_stats(pb, cb)
                rows += r
                m = re.match(r"model\.layers\.(\d+)\.", n)
                grp = n.split(".")[1] if not m else ("lower" if int(m.group(1)) < nl / 2 else "upper")
                per.setdefault(grp, []).append(fr)
                del pb, cb
            w = np.array([r[0] for r in rows], float)
            meas = np.array([r[1] for r in rows])
            pr = np.array([r[2] for r in rows])
            pc = np.array([r[3] for r in rows])
            mae_r = float((w * np.abs(meas - pr)).sum() / w.sum() * 100)
            mae_c = float((w * np.abs(meas - pc)).sum() / w.sum() * 100)
            key = f"{e['parent_short']}>{e['child_short']}"
            out.setdefault(fam, {})[key] = dict(
                n_tensors=len(sel), n_binades=len(rows), mae_pp_rounded_restart=mae_r, mae_pp_continue=mae_c,
                verdict="restart" if mae_r < mae_c else "continue",
                frac_changed_by_group={g: float(np.mean(x)) for g, x in per.items()})
            print(fam, key, f"restart {mae_r:.2f}pp continue {mae_c:.2f}pp", {g: round(float(np.mean(x)), 4) for g, x in per.items()},
                  f"{time.time()-t0:.0f}s", flush=True)
    json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
