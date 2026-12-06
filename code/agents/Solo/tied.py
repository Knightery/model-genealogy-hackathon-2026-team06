"""Solo E3-E6 on tied families G12, G31 (tensor-major). Per checkpoint statistics use that checkpoint only;
control and fc7a68/d3b383 are read together only to build truth (E3 rows changed, T3 relative step)."""
import sys, re, time, json
sys.path.insert(0, "/home/team06/wg/agents/Solo")
import numpy as np, torch, sl
from scipy.ndimage import median_filter

torch.manual_seed(0)
FAMS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["G31", "G12"]
EMB = "model.embed_tokens.weight"
SMALL = ("layer_scalar", "q_norm", "k_norm", "layernorm")
DEPTHS = (0.1, 0.3, 0.5, 0.7, 0.9)
SVDT = ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj")
DOSE = {"G31": ("fc7a68f0c333419bad1899a077b74179", "d3b3835d3dc148b9a89afae76e9b559a")}


def bits(repo, n):
    dt, mm = sl.raw(repo, n)
    assert dt == "BF16", (repo, n, dt)
    return torch.from_numpy(np.asarray(mm).view(np.int16)).cuda()


def e4(b):
    n = b.numel()
    f = b.flatten()
    h = torch.zeros(65536, dtype=torch.int64, device="cuda")
    z = [0, 0, 0]
    for s in range(0, n, 1 << 27):
        u = f[s:s + (1 << 27)].to(torch.int32) & 0xFFFF
        h += torch.bincount(u, minlength=65536)
        for k, msk in enumerate((1, 3, 7)):
            z[k] += int(((u & msk) == 0).sum())
        del u
    nun = int((h > 0).sum())
    return [z[0] / n, z[1] / n, z[2] / n, 1.0 - nun / n]


def e5(x):
    _, s, _ = torch.svd_lowrank(x, q=80, niter=4)
    s = s[:64].double()
    fro2 = float((x.double() ** 2).sum())
    return [fro2 / float(s[0] ** 2), float(s[0] / s[31]), float(s[0] / s[63])]


for fam in FAMS:
    t0 = time.time()
    ctrl = sl.CONTROLS[fam]
    stu = [m for m in sl.FAM[fam]["members"] if sl.FAM[fam]["split"].get(m) in ("public", "private")]
    ck = [ctrl] + stu
    names = [n for n in sl.names(stu[0]) if n in set(sl.names(ctrl))]
    L = 1 + max(int(m.group(1)) for n in names for m in [re.search(r"layers\.(\d+)\.", n)] if m)
    svd_names = [f"model.layers.{round(d * (L - 1))}.{t}.weight" for d in DEPTHS for t in SVDT]
    E4 = {m: {} for m in ck}; E5 = {m: {} for m in ck}; SM = {m: {} for m in ck}
    step = {m: {} for m in DOSE.get(fam, ())}
    E3 = {}
    for i, n in enumerate(names):
        cb = bits(ctrl, n)
        cf = cb.view(torch.bfloat16).float()
        for m in ck:
            b = cb if m == ctrl else bits(m, n)
            x = b.view(torch.bfloat16).float()
            E4[m][n] = e4(b)
            if n in svd_names:
                E5[m][n] = e5(x)
            if x.numel() <= 70000 and any(k in n for k in SMALL):
                SM[m][n] = x.flatten().cpu().numpy()
            if m in step:
                step[m][n] = float((x - cf).norm() / cf.norm())
            if n == EMB and m != ctrl:
                nr = x.double().norm(dim=1).cpu().numpy()
                sc = np.abs(nr - median_filter(nr, size=2001, mode="nearest"))
                lab = (b != cb).any(1).cpu().numpy()
                E3[m] = (sc, lab)
            del b, x
        del cb, cf
        torch.cuda.empty_cache()
        if i % 50 == 0:
            print(fam, i, len(names), f"{time.time() - t0:.0f}s", flush=True)
    # E6 roughness: per parameter type, layers in depth order grouped by shape, mean squared 2nd difference
    E6 = {}
    for m in ck:
        types = {}
        for n, v in SM[m].items():
            mm = re.search(r"layers\.(\d+)\.(.*)", n)
            if mm:
                types.setdefault(mm.group(2), []).append((int(mm.group(1)), v))
        r = {}
        for t, lst in types.items():
            lst.sort(key=lambda z: z[0])
            grp = {}
            for _, v in lst:
                grp.setdefault(v.shape, []).append(v.astype(np.float64))
            vals = [np.mean(np.diff(np.stack(g), 2, axis=0) ** 2) for g in grp.values() if len(g) >= 3]
            if vals:
                r[t] = float(np.mean(vals))
        E6[m] = r
    np.savez_compressed(f"{sl.OUT}/tied_{fam}.npz", **{f"E3s_{m[:6]}": v[0] for m, v in E3.items()},
                        **{f"E3l_{m[:6]}": v[1] for m, v in E3.items()})
    sl.dump(dict(ctrl=ctrl, students=stu, names=names, svd_names=svd_names, E4=E4, E5=E5, E6=E6, step=step,
                 E3pos={m[:6]: int(v[1].sum()) for m, v in E3.items()}),
            f"tied_{fam}.json")
    print(fam, "done", time.time() - t0, flush=True)
