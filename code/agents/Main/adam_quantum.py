"""Adam quantum test on untied input embeddings. Weights only.

Prediction. Adam divides each gradient by its own running size. A token that appears in exactly ONE optimizer
step therefore moves every element of its input-embedding row by the same magnitude

    q = C * lr(step) * sqrt(1 - b2**step),   C = (1-b1) / sqrt(1-b2) / (1 - b1/sqrt(b2))  (31.8 for b1=.9, b2=.999)

whatever the gradient was. A row seen in n steps is a sum of n such sign patterns.

Measurement. bf16 stores 8 significant bits, so one ULP is 2**(e-7) for a value in [2**e, 2**(e+1)).
On elements whose PARENT value is tiny the ULP is far below q, and child - parent equals the true float32
displacement to within that ULP. Those are the "fine" elements; every statistic below uses only them.

Output per edge: exponent ladder (all elements), per-row moments on fine sets, raw fine values for sample rows.
"""
import glob, json, os, struct, sys
import numpy as np, torch

sys.path.insert(0, "/home/team06/wg/lib")
import wg

dev = "cuda"
OUT = "/home/team06/wg/results/Main/quantum"
os.makedirs(OUT, exist_ok=True)
EXPS = [-8, -9, -10, -11, -12, -13, -14]  # fine set E: parent exponent e <= E, i.e. |w| < 2**(E+1), ULP <= 2**(E-7)
CH = 4096


def raw(repo, suffix):
    snaps = [p for h in wg.HUB_DIRS for p in glob.glob(f"{h}/models--henryac--{repo}/snapshots/*")]
    for fn in sorted(glob.glob(snaps[0] + "/weights-*.safetensors")):
        with open(fn, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        for k, v in h.items():
            if k != "__metadata__" and k.endswith(suffix) and len(v["shape"]) == 2 and v["shape"][0] > 100000:
                assert v["dtype"] == "BF16", v["dtype"]
                mm = np.memmap(fn, dtype=np.int16, mode="r", offset=8 + n + v["data_offsets"][0], shape=tuple(v["shape"]))
                return torch.from_numpy(np.ascontiguousarray(mm)).to(dev)
    raise KeyError((repo, suffix))


def analyse(fam, a, b, tag, suffix):
    A = raw(wg.resolve(a), suffix)
    B = raw(wg.resolve(b), suffix)
    V, d = A.shape
    ladder = torch.zeros(256, 4, dtype=torch.float64, device=dev)  # n, n_changed, sum d^2, sum |d|
    S = torch.zeros(len(EXPS), V, 5, dtype=torch.float64, device=dev)  # n, n_nonzero, sum|d|, sum d^2, sum d^4
    nch = torch.zeros(V, dtype=torch.int64, device=dev)
    for s in range(0, V, CH):
        a16, b16 = A[s:s + CH], B[s:s + CH]
        dl = (b16.view(torch.bfloat16).float() - a16.view(torch.bfloat16).float()).double()
        ef = (a16.int() >> 7) & 0xFF
        nz = dl != 0
        nch[s:s + CH] = nz.sum(1)
        idx = ef.flatten().long()
        ladder[:, 0] += torch.bincount(idx, minlength=256)
        ladder[:, 1] += torch.bincount(idx, weights=nz.flatten().double(), minlength=256)
        ladder[:, 2] += torch.bincount(idx, weights=dl.flatten() ** 2, minlength=256)
        ladder[:, 3] += torch.bincount(idx, weights=dl.flatten().abs(), minlength=256)
        e = ef - 127
        for i, E in enumerate(EXPS):
            m = (e <= E) & (ef > 0)
            md = m.double()
            S[i, s:s + CH, 0] = md.sum(1)
            S[i, s:s + CH, 1] = (m & nz).double().sum(1)
            S[i, s:s + CH, 2] = (dl.abs() * md).sum(1)
            S[i, s:s + CH, 3] = (dl ** 2 * md).sum(1)
            S[i, s:s + CH, 4] = (dl ** 4 * md).sum(1)
    S = S.cpu().numpy()
    ladder = ladder.cpu().numpy()
    nch = nch.cpu().numpy()
    key = f"{fam}_{tag}_{a}_{b}"
    print(f"\n=== {key}  shape {V}x{d}  rows moved {(nch > 0).sum()}  elements changed {nch.sum() / (V * d):.4f}", flush=True)
    print("  ladder: exponent e (|w| in [2^e, 2^(e+1)), ULP 2^(e-7)) | share of elements | fraction changed | rms change | rms change / ULP")
    tot = ladder[:, 0].sum()
    for ef in range(127 - 22, 127 + 2):
        n = ladder[ef, 0]
        if n < 1000:
            continue
        e = ef - 127
        rms = np.sqrt(ladder[ef, 2] / n)
        print(f"    e={e:4d}  share {n / tot:8.5f}  changed {ladder[ef, 1] / n:6.3f}  rms {rms:9.3e}  rms/ULP {rms / 2.0 ** (e - 7):9.2f}")
    # per-row summary on the fine set E = -11 (ULP <= 3.8e-6)
    for i, E in enumerate(EXPS):
        n, nzr, s1, s2, s4 = (S[i, :, j] for j in range(5))
        ok = (n >= 16) & (nzr > 0)
        if ok.sum() == 0:
            continue
        q = np.sqrt(s2[ok] / n[ok])
        kap = (s4[ok] / n[ok]) / (s2[ok] / n[ok]) ** 2
        cov = nzr[ok] / n[ok]
        print(f"  fine set e<={E}: rows with >=16 fine elements and any change {ok.sum()}; median fine elements/row {np.median(n[ok]):.0f}")
        print(f"     q = rms change on fine elements: quantiles 1/10/50/90/99 % = " + " ".join(f"{v:.3e}" for v in np.quantile(q, [.01, .1, .5, .9, .99])))
        print(f"     kurtosis m4/m2^2 (1 = one sign pattern, 2 = two, 3 = Gaussian): quantiles 1/10/50/90 % = " + " ".join(f"{v:.2f}" for v in np.quantile(kap, [.01, .1, .5, .9])))
        full = cov > 0.9
        print(f"     rows where >90 % of fine elements moved: {full.sum()}; of these kurtosis < 1.15: {(full & (kap < 1.15)).sum()}, < 1.5: {(full & (kap < 1.5)).sum()}")
        sel = full & (kap < 1.15)
        if sel.sum() > 20:
            qq = q[sel]
            print(f"     candidate once-seen rows: q quantiles 1/5/25/50/75/95/99 % = " + " ".join(f"{v:.3e}" for v in np.quantile(qq, [.01, .05, .25, .5, .75, .95, .99])))
            hist, edges = np.histogram(qq, bins=20, range=(0, np.quantile(qq, .995)))
            print("     histogram of q for candidate once-seen rows (20 linear bins up to the 99.5 % point): " + " ".join(str(h) for h in hist))
    # per-row order statistics of |change| on two fine sets (robust test of "one magnitude per row")
    QS = (0.10, 0.25, 0.50, 0.75, 0.90, 1.0)
    PCT = {}
    for E in (-10, -12):
        out = torch.full((V, len(QS)), float("nan"), device=dev)
        step = max(256, (1 << 24) // d)
        for s in range(0, V, step):
            a16, b16 = A[s:s + step], B[s:s + step]
            ef = (a16.int() >> 7) & 0xFF
            m = ((ef - 127) <= E) & (ef > 0)
            ad = (b16.view(torch.bfloat16).float() - a16.view(torch.bfloat16).float()).abs()
            ad = torch.where(m, ad, torch.full_like(ad, float("inf")))
            srt, _ = ad.sort(dim=1)
            cnt = m.sum(1)
            for j, qv in enumerate(QS):
                pos = ((cnt.float() - 1).clamp(min=0) * qv).round().long().clamp(max=d - 1)
                val = srt.gather(1, pos[:, None])[:, 0]
                out[s:s + step, j] = torch.where(cnt > 0, val, torch.full_like(val, float("nan")))
        PCT[E] = out.cpu().numpy()
    # raw fine values for sample rows (fine set e <= -10): 400 rows spread over q
    i = EXPS.index(-10)
    n, nzr, s2 = S[i, :, 0], S[i, :, 1], S[i, :, 3]
    ok = np.where((n >= 24) & (nzr > 0))[0]
    q = np.sqrt(s2[ok] / n[ok])
    order = ok[np.argsort(q)]
    pick = order[np.unique(np.linspace(0, len(order) - 1, 400).astype(int))] if len(order) else np.array([], dtype=int)
    samp = np.empty(len(pick), dtype=object)
    for j, r in enumerate(pick):
        a16, b16 = A[r], B[r]
        ef = (a16.int() >> 7) & 0xFF
        m = ((ef - 127) <= -10) & (ef > 0)
        dl = (b16.view(torch.bfloat16).float() - a16.view(torch.bfloat16).float())[m]
        samp[j] = np.stack([dl.cpu().numpy(), (ef[m] - 127).cpu().numpy().astype(np.float32)])
    np.savez_compressed(f"{OUT}/{key}.npz", S=S.astype(np.float32), ladder=ladder, nch=nch, exps=np.array(EXPS),
                        pct_m10=PCT[-10], pct_m12=PCT[-12], pct_q=np.array(QS), sample_rows=pick, sample=samp)
    p10 = PCT[-10]
    good = (S[EXPS.index(-10), :, 0] >= 24) & np.isfinite(p10[:, 0]) & (p10[:, 0] > 0)
    ratio = p10[good, 4] / p10[good, 1]
    print(f"  fine set e<=-10, rows with >=24 fine elements all of whose lowest decile moved: {good.sum()}; p90/p25 of |change| within a row: quantiles 1/5/25/50 % = " + " ".join(f"{v:.2f}" for v in np.quantile(ratio, [.01, .05, .25, .5])) + f"; rows with p90/p25 < 1.15: {(ratio < 1.15).sum()}, < 1.3: {(ratio < 1.3).sum()}", flush=True)
    del A, B
    torch.cuda.empty_cache()


EDGES = {
    "O21": [("9e85d3", "d13727"), ("d13727", "5ea7dc"), ("5ea7dc", "397bf0"), ("397bf0", "466465")],
    "L70": [("9a2b75", "fb32c4"), ("fb32c4", "fe289b")],
    "A9": [("de732c", "9bce30"), ("9bce30", "7bfc48"), ("7bfc48", "627607"), ("627607", "f4d6b9")],
}
want = sys.argv[1:] or list(EDGES)
for fam in want:
    for a, b in EDGES[fam]:
        analyse(fam, a, b, "in", "embed_tokens.weight")
print("QUANTUM_DONE", flush=True)
