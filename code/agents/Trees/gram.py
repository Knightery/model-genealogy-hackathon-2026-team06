"""Full-tensor Gram of family members (weights only).

For family FAM with vectors v_0..v_{k-1} (members sorted, then control if any), reference r = control
(else member 0).  Per tensor t we store
  G[t]  (k x k, float64): Gram of X = [W_r, W_1-W_r, ..., W_{k-1}-W_r] in the order of `order`
        (row/col of the reference holds W_r itself), so every <W_a-W_b, W_c-W_d> is linear algebra;
  NE[t] (k x k, int64): number of elements whose bf16 bit patterns differ between members a and b;
  numel[t].
Output: /home/team06/wg/results/Trees/gram_<FAM>.npz
usage: python gram.py FAM [FAM ...]
"""
import glob
import json
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import wg

OUT = "/home/team06/wg/results/Trees"
os.makedirs(OUT, exist_ok=True)
CHUNK = 96 * 2**20  # elements per member per job
dev = torch.device("cuda")


def snap(repo):
    for hub in wg.HUB_DIRS:
        g = glob.glob(os.path.join(hub, f"models--{wg.ORG}--{repo}", "snapshots", "*"))
        if g:
            return g[0]
    raise FileNotFoundError(repo)


class Control:
    """bf16 memmaps out of a multi-tensor-shard control; student name model.X -> model.language_model.X."""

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

    def raw(self, name):
        cn = self.cname(name)
        fn = self.wm[cn]
        h, off = self.hdr[fn]
        v = h[cn]
        assert v["dtype"] == "BF16", v
        return np.memmap(os.path.join(self.dir, fn), dtype=np.uint16, mode="r",
                         offset=off + v["data_offsets"][0], shape=tuple(v["shape"]))


def raw_member(repo, name):
    dt, mm = wg.load_raw(repo, name)
    assert dt == "BF16", (repo, name, dt)
    return mm


PUBROOT = {  # public original releases downloaded to the node (dl.py)
    "O21": "/home/team06/wg/hf/pub/models--unsloth--gpt-oss-20b-BF16",
    "L70": "/home/team06/wg/hf/pub/models--unsloth--Meta-Llama-3.1-70B-Instruct",
    "A9": "/home/team06/wg/hf/pub/models--cpral--Apertus-V1.5-8B-ungated",
}


def run(fam, with_root=False):
    F = wg.families()[fam]
    members = sorted(F["members"])
    ctrl = F.get("control")
    order = members + ([ctrl] if ctrl else [])
    src = {}  # index in order -> Control-like loader (multi-tensor shards)
    if ctrl:
        src[len(order) - 1] = Control(ctrl)
    if with_root:
        d = PUBROOT[fam]
        order.append("pub:" + d.split("models--", 1)[1].replace("--", "/"))
        src[len(order) - 1] = Control(path=glob.glob(d + "/snapshots/*")[0])
    k = len(order)
    ref = k - 1 if src else 0
    names = wg.tensor_names(members[0])
    for C in src.values():
        names = [n for n in names if C.cname(n) is not None]
    shapes = {}
    for n in names:
        h, _ = wg.header(members[0], wg.name2file(members[0])[n])
        shapes[n] = tuple(h[n]["shape"])
    for C in src.values():  # shape mismatches (e.g. padded vocab) are dropped from the Gram and listed
        bad = [n for n in names if tuple(C.raw(n).shape) != shapes[n]]
        print(C.dir, "shape mismatch:", [(n, shapes[n], tuple(C.raw(n).shape)) for n in bad], flush=True)
        names = [n for n in names if n not in bad]
    # jobs: (tensor index, flat start, flat end)
    jobs = []
    for ti, n in enumerate(names):
        N = int(np.prod(shapes[n])) if shapes[n] else 1
        for s in range(0, N, CHUNK):
            jobs.append((ti, s, min(N, s + CHUNK)))
    T = len(names)
    G = np.zeros((T, k, k), np.float64)
    NE = np.zeros((T, k, k), np.int64)
    numel = np.array([int(np.prod(shapes[n])) if shapes[n] else 1 for n in names], np.int64)
    print(f"{fam}: k={k} order={[o[:6] for o in order]} ref={order[ref][:6]} tensors={T} jobs={len(jobs)} "
          f"params={numel.sum()/1e9:.2f}B", flush=True)

    inner = ThreadPoolExecutor(k)

    def load(job):
        ti, s, e = job
        n = names[ti]

        def one(i):
            mm = src[i].raw(n) if i in src else raw_member(order[i], n)
            a = np.array(mm.reshape(-1)[s:e])
            del mm
            return a

        arrs = list(inner.map(one, range(k)))
        host = torch.from_numpy(np.stack(arrs).view(np.int16)).pin_memory()
        return job, host

    t0 = time.time()
    done_bytes = 0
    with ThreadPoolExecutor(3) as ex:
        futs = [ex.submit(load, j) for j in jobs[:3]]
        nxt = 3
        for jn in range(len(jobs)):
            job, host = futs[jn].result()
            futs[jn] = None
            if nxt < len(jobs):
                futs.append(ex.submit(load, jobs[nxt]))
                nxt += 1
            ti, s, e = job
            bits = host.to(dev, non_blocking=True)
            x = bits.view(torch.bfloat16).float()
            x[torch.arange(k, device=dev) != ref] -= x[ref]
            x64 = x.double()
            G[ti] += (x64 @ x64.T).cpu().numpy()
            ne = torch.zeros((k, k), dtype=torch.int64, device=dev)
            for a in range(k):
                ne[a] = (bits != bits[a]).sum(1)
            NE[ti] += ne.cpu().numpy()
            done_bytes += host.numel() * 2
            del bits, x, x64, host
            if jn % 200 == 0 or jn == len(jobs) - 1:
                dt = time.time() - t0
                print(f"  {fam} job {jn+1}/{len(jobs)} {done_bytes/1e9:.1f} GB {done_bytes/1e9/max(dt,1e-9):.2f} GB/s "
                      f"{dt:.0f}s", flush=True)
    np.savez(os.path.join(OUT, f"gram_{fam}{'_root' if with_root else ''}.npz"), names=np.array(names), order=np.array(order), ref=ref,
             G=G, NE=NE, numel=numel)
    print(f"{fam} saved {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    wr = "--root" in sys.argv
    for fam in [a for a in sys.argv[1:] if not a.startswith("--")]:
        run(fam, with_root=wr)
