"""Microscope clock. Weights only.

bf16 keeps 8 significant bits, so the stored difference of two checkpoints is a rounded version of what the
optimizer did. But one ULP is 2**(e-7) for a value in [2**e, 2**(e+1)): on elements whose PARENT value is tiny
the ULP is far below the training displacement, and child - parent is the physical float32 displacement.
This script collects displacement statistics on those "fine" elements only (parent exponent e <= EMAX),
per training stage, per tensor, per parent binade, so the cut can be chosen afterwards.

usage: microscope.py SPEC.json FAM [part nparts]
SPEC[FAM] = {"ckpts": [...], "shards": [...ids stored as multi-tensor shards...],
             "stages": [[parent, child, label], ...], "pairs": [[i, j, kind], ...]}
Output /home/team06/wg/results/Main/microscope/<FAM>[_p<part>].npz:
  S (T, n_stages, NB, 4): n, n_changed, sum d^2, sum d^4 per parent binade (index = bf16 exponent field)
  A (T, n_stages, 3): all elements: n, n_changed, sum d^2 (the stored, rounded quantities)
  H (T, n_stages, 61): histogram of floor(2*log2|d|)+70 over changed elements with parent e <= -13
  X (T, n_pairs, NB, 4): n, sum d1*d2, sum d1^2, sum d2^2 on elements fine in both parents (binade = coarser one)
"""
import glob, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, "/home/team06/wg/lib")
import wg

OUT = "/home/team06/wg/results/Main/microscope"
os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda")
EMAX = -10
LIM = 127 + EMAX
NB = LIM + 1
CHUNK = 48 * 2**20
PUBROOT = {
    "O21": "/home/team06/wg/hf/pub/models--unsloth--gpt-oss-20b-BF16",
    "L70": "/home/team06/wg/hf/pub/models--unsloth--Meta-Llama-3.1-70B-Instruct",
    "A9": "/home/team06/wg/hf/pub/models--cpral--Apertus-V1.5-8B-ungated",
}


def snap(repo):
    for hub in wg.HUB_DIRS:
        g = glob.glob(os.path.join(hub, f"models--{wg.ORG}--{repo}", "snapshots", "*"))
        if g:
            return g[0]
    raise FileNotFoundError(repo)


class Shards:
    """bf16 memmaps out of a checkpoint stored as multi-tensor shards (controls, public roots)."""

    def __init__(self, repo=None, path=None):
        self.dir = path or snap(repo)
        self.wm = json.load(open(os.path.join(self.dir, "model.safetensors.index.json")))["weight_map"]
        self.hdr = {}
        for fn in set(self.wm.values()):
            with open(os.path.join(self.dir, fn), "rb") as f:
                self.hdr[fn] = wg._read_header(f)

    def cname(self, name):
        if name in self.wm:
            return name
        alt = name.replace("model.", "model.language_model.", 1)
        return alt if alt in self.wm else None

    def shape(self, name):
        cn = self.cname(name)
        return tuple(self.hdr[self.wm[cn]][0][cn]["shape"])

    def raw(self, name):
        cn = self.cname(name)
        fn = self.wm[cn]
        h, off = self.hdr[fn]
        v = h[cn]
        assert v["dtype"] == "BF16", v
        return np.memmap(os.path.join(self.dir, fn), dtype=np.uint16, mode="r", offset=off + v["data_offsets"][0], shape=tuple(v["shape"]))


def run(fam, spec, part, nparts):
    ck = spec["ckpts"]
    k = len(ck)
    ix = {c: i for i, c in enumerate(ck)}
    loaders = {}
    for i, c in enumerate(ck):
        if c.startswith("pub:"):
            loaders[i] = Shards(path=glob.glob(PUBROOT[fam] + "/snapshots/*")[0])
        elif c in spec["shards"]:
            loaders[i] = Shards(c)
    members = [c for i, c in enumerate(ck) if i not in loaders]
    shapes = {}
    for n in wg.tensor_names(members[0]):
        h, _ = wg.header(members[0], wg.name2file(members[0])[n])
        sh = tuple(h[n]["shape"])
        if len(sh) >= 2 and int(np.prod(sh)) >= 2**20 and h[n]["dtype"] == "BF16":
            shapes[n] = sh
    names = [n for n in shapes if all(L.cname(n) is not None and L.shape(n) == shapes[n] for L in loaders.values())]
    dropped = [n for n in shapes if n not in names]
    names = [n for j, n in enumerate(names) if j % nparts == part]
    stages = [(ix[p], ix[c]) for p, c, _ in spec["stages"]]
    pairs = [(i, j) for i, j, _ in spec["pairs"]]
    parents = sorted({p for p, _ in stages})
    T, nS, nP = len(names), len(stages), len(pairs)
    numel = np.array([int(np.prod(shapes[n])) for n in names], np.int64)
    print(f"{fam} part {part}/{nparts}: ckpts {k} tensors {T} ({numel.sum() / 1e9:.2f}B elements) stages {nS} pairs {nP}; dropped (shape/name): {dropped[:6]}", flush=True)
    S = np.zeros((T, nS, NB, 4)); A = np.zeros((T, nS, 3)); H = np.zeros((T, nS, 61)); X = np.zeros((T, nP, NB, 4))
    jobs = [(ti, s, min(int(numel[ti]), s + CHUNK)) for ti in range(T) for s in range(0, int(numel[ti]), CHUNK)]
    inner = ThreadPoolExecutor(min(k, 32))

    def load(job):
        ti, s, e = job
        n = names[ti]

        def one(i):
            mm = loaders[i].raw(n) if i in loaders else wg.load_raw(ck[i], n)[1]
            a = np.array(mm.reshape(-1)[s:e])
            del mm
            return a

        return job, torch.from_numpy(np.stack(list(inner.map(one, range(k)))).view(np.int16))

    t0 = time.time()
    gb = 0.0
    with ThreadPoolExecutor(2) as ex:
        futs = [ex.submit(load, j) for j in jobs[:2]]
        nxt = 2
        for jn in range(len(jobs)):
            (ti, s, e), host = futs[jn].result()
            futs[jn] = None
            if nxt < len(jobs):
                futs.append(ex.submit(load, jobs[nxt]))
                nxt += 1
            bits = host.to(dev)
            gb += bits.numel() * 2 / 1e9
            x = bits.view(torch.bfloat16).float()
            par = {}
            for p in parents:
                efp = (bits[p].int() >> 7) & 0xFF
                fm = efp <= LIM
                idx = fm.nonzero(as_tuple=True)[0]
                par[p] = (efp, fm, idx, efp[idx].long(), x[p][idx])
            Sg = torch.zeros((nS, NB, 4), dtype=torch.float64, device=dev)
            Ag = torch.zeros((nS, 3), dtype=torch.float64, device=dev)
            Hg = torch.zeros((nS, 61), dtype=torch.float64, device=dev)
            Xg = torch.zeros((nP, NB, 4), dtype=torch.float64, device=dev)
            dc = {}
            for si, (p, c) in enumerate(stages):
                _, _, idx, b, xp = par[p]
                d = (x[c][idx] - xp).double()
                dc[si] = d
                d2 = d * d
                nz = d != 0
                Sg[si, :, 0] = torch.bincount(b, minlength=NB)
                Sg[si, :, 1] = torch.bincount(b, weights=nz.double(), minlength=NB)
                Sg[si, :, 2] = torch.bincount(b, weights=d2, minlength=NB)
                Sg[si, :, 3] = torch.bincount(b, weights=d2 * d2, minlength=NB)
                m13 = nz & (b <= 127 - 13)
                if m13.any():
                    lb = torch.floor(2 * torch.log2(d[m13].abs())).long().clamp(-70, -10) + 70
                    Hg[si] = torch.bincount(lb, minlength=61)
                da = x[c] - x[p]
                Ag[si, 0] = da.numel()
                Ag[si, 1] = (da != 0).sum()
                Ag[si, 2] = (da.double() ** 2).sum()
                del da
            for pi, (s1, s2) in enumerate(pairs):
                p1, c1 = stages[s1]
                p2, c2 = stages[s2]
                if p1 == p2:
                    b, d1, d2 = par[p1][3], dc[s1], dc[s2]
                else:
                    idx = (par[p1][1] & par[p2][1]).nonzero(as_tuple=True)[0]
                    b = torch.maximum(par[p1][0][idx], par[p2][0][idx]).long()
                    d1 = (x[c1][idx] - x[p1][idx]).double()
                    d2 = (x[c2][idx] - x[p2][idx]).double()
                Xg[pi, :, 0] = torch.bincount(b, minlength=NB)
                Xg[pi, :, 1] = torch.bincount(b, weights=d1 * d2, minlength=NB)
                Xg[pi, :, 2] = torch.bincount(b, weights=d1 * d1, minlength=NB)
                Xg[pi, :, 3] = torch.bincount(b, weights=d2 * d2, minlength=NB)
            S[ti] += Sg.cpu().numpy(); A[ti] += Ag.cpu().numpy(); H[ti] += Hg.cpu().numpy(); X[ti] += Xg.cpu().numpy()
            del bits, x, par, dc, host
            if jn % 40 == 0 or jn == len(jobs) - 1:
                dt = time.time() - t0
                print(f"  {fam} p{part} chunk {jn + 1}/{len(jobs)} {gb:.0f} GB {gb / max(dt, 1e-9):.2f} GB/s {dt:.0f}s", flush=True)
    tag = f"{fam}_p{part}" if nparts > 1 else fam
    np.savez_compressed(f"{OUT}/{tag}.npz", names=np.array(names), numel=numel, ckpts=np.array(ck),
                        stages=np.array(spec["stages"]), pairs=np.array(spec["pairs"], dtype=object),
                        S=S, A=A, H=H, X=X, emax=EMAX)
    print(f"MICROSCOPE_DONE {tag} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1]))
    fam = sys.argv[2]
    part, nparts = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    run(fam, spec[fam], part, nparts)
