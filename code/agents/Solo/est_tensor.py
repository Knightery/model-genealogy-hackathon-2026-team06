"""Single-checkpoint per-tensor statistics. No reference checkpoint is touched per checkpoint.
usage: est_tensor.py FAM STRIDE [prefix,prefix,...]
Per checkpoint writes OUT/tensor/<fam>_<id6>.npz:
  cheap (all tensors): n, fro, std, kurt, frac0, lsb, chi2 low2/low3, n_unique, entropy, rough (2nd-diff chi2),
                       mantissa histogram (128), exponent histogram (256)
  spectra (2-D matrices of every STRIDE-th layer): full singular values (float64 Gram eigvalsh)
  small: every tensor with <= 70000 entries verbatim (norm gains, layer scalars) as raw bits
"""
import sys, re, time, os
sys.path.insert(0, "/home/team06/wg/agents/Solo")
import numpy as np, torch, sl

fam, stride = sys.argv[1], int(sys.argv[2])
only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
os.makedirs(f"{sl.OUT}/tensor", exist_ok=True)
dev = "cuda"
mem = sl.members(fam)
if fam == "G12":
    sp = sl.FAM["G12"]["split"]
    mem = [m for m in mem if sp.get(m) != "non-challenge"]
if only:
    mem = [m for m in mem if any(m.startswith(p) for p in only)]
# order: control, public, private
mem = sorted(mem, key=lambda m: (not sl.is_control(m), sl.FAM[fam]["split"].get(m, "x") != "public", m))
MANT = torch.arange(65536, device=dev) & 127
INNER = (MANT >= 2) & (MANT <= 125)


def cheap(bits_i64):
    n = bits_i64.numel()
    h = torch.bincount(bits_i64, minlength=65536).double()
    mant = torch.zeros(128, device=dev, dtype=torch.float64).index_add_(0, MANT, h)
    expo = torch.zeros(512, device=dev, dtype=torch.float64).index_add_(0, torch.arange(65536, device=dev) >> 7, h)
    lsb = float(mant[1::2].sum() / n)
    low2 = torch.stack([mant[k::4].sum() for k in range(4)])
    low3 = torch.stack([mant[k::8].sum() for k in range(8)])
    chi2_2 = float(((low2 - n / 4) ** 2 / (n / 4)).sum())
    chi2_3 = float(((low3 - n / 8) ** 2 / (n / 8)).sum())
    nz = h > 0
    p = h[nz] / n
    ent = float(-(p * p.log2()).sum())
    # second-difference roughness inside binades
    a, b, c = h[:-2], h[1:-1], h[2:]
    den = a + 4 * b + c
    ok = INNER[1:-1] & (den >= 120)
    r = ((a - 2 * b + c) ** 2 / den.clamp(min=1))[ok]
    rough = float(r.mean()) if r.numel() else float("nan")
    # odd/even parity z inside well populated values
    zpar = float((mant[1::2].sum() - mant[0::2].sum()) / np.sqrt(n))
    zero = float((h[0] + h[32768]) / n)
    return dict(n=n, lsb=lsb, chi2_low2=chi2_2, chi2_low3=chi2_3, n_unique=int(nz.sum()), entropy=ent,
                rough=rough, rough_n=int(r.numel()), zpar=zpar, frac0=zero), mant.cpu().numpy(), expo.cpu().numpy()


def moments(x):
    x = x.double().flatten()
    m = x.mean(); v = x.var(); s = v.sqrt()
    k = float(((x - m) ** 4).mean() / v ** 2) if v > 0 else float("nan")
    return dict(fro=float(x.norm()), mean=float(m), std=float(s), kurt=k, absmax=float(x.abs().max()))


def spectrum(x):
    x = x.double()
    g = x @ x.T if x.shape[0] <= x.shape[1] else x.T @ x
    ev = torch.linalg.eigvalsh(g)
    return ev.clamp(min=0).sqrt().flip(0).cpu().numpy()


for repo in mem:
    outp = f"{sl.OUT}/tensor/{fam}_{repo[:6]}.npz"
    if os.path.exists(outp):
        print("skip", outp); continue
    t0 = time.time()
    nm = sl.names(repo)
    rec, mants, expos, spec, small = {}, {}, {}, {}, {}
    for name in nm:
        dt, mm = sl.raw(repo, name)
        a = np.asarray(mm)
        if dt != "BF16":
            x = torch.from_numpy(np.ascontiguousarray(a)).to(dev).float()
            rec[name] = dict(dtype=dt, shape=list(a.shape), **moments(x))
            if a.size <= 70000:
                small[name] = a.copy()
            continue
        bits = torch.from_numpy(a.view(np.int16)).to(dev)
        x = bits.view(torch.bfloat16).float()
        c, mant, expo = cheap(bits.long() & 0xFFFF)
        rec[name] = dict(dtype=dt, shape=list(a.shape), **c, **moments(x))
        mants[name] = mant.astype(np.int64); expos[name] = expo.astype(np.int64)
        if a.size <= 70000:
            small[name] = a.copy()
        m = re.search(r"layers\.(\d+)\.", name)
        if x.ndim == 2 and m and int(m.group(1)) % stride == 0 and min(x.shape) > 64:
            spec[name] = spectrum(x)
        del bits, x
    np.savez_compressed(outp, rec=np.array([rec], dtype=object), mant=np.array([mants], dtype=object),
                        expo=np.array([expos], dtype=object), spec=np.array([spec], dtype=object),
                        small=np.array([small], dtype=object))
    print(f"{fam} {repo[:6]} tensors {len(nm)} spectra {len(spec)} {time.time()-t0:.0f}s", flush=True)
