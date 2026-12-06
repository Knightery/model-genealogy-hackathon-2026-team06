"""Per-member, per-tensor raw moments (sum x^p, p=1..4, float64) for MoTHer kurtosis.
Also per tensor, for each member, moments of its delta from the family reference (control, else
the public base if given via extra npy dir? no: ref = order[ref] in gram file), p=1..4.
Output: /home/team06/wg/results/Trees/moments_<FAM>.npz  (M[t, k, 4], DM[t, k, 4], numel[t])
usage: python moments.py FAM [FAM ...]"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import wg
from gram import Control, raw_member, OUT, CHUNK, PUBROOT
import glob

dev = torch.device("cuda")


def run(fam, suffix=""):
    z = np.load(os.path.join(OUT, f"gram_{fam}{suffix}.npz"))
    names = [str(n) for n in z["names"]]
    order = [str(o) for o in z["order"]]
    ref = int(z["ref"])
    numel = z["numel"]
    F = wg.families()[fam]
    ctrl = F.get("control")
    src = {}
    for i, o in enumerate(order):
        if o == ctrl:
            src[i] = Control(ctrl)
        elif o.startswith("pub:"):
            src[i] = Control(path=glob.glob(PUBROOT[fam] + "/snapshots/*")[0])
    k = len(order)
    jobs = [(ti, s, min(int(numel[ti]), s + CHUNK)) for ti in range(len(names)) for s in range(0, int(numel[ti]), CHUNK)]
    M = np.zeros((len(names), k, 4))
    DM = np.zeros((len(names), k, 4))
    inner = ThreadPoolExecutor(k)

    def load(job):
        ti, s, e = job
        n = names[ti]

        def one(i):
            mm = src[i].raw(n) if i in src else raw_member(order[i], n)
            a = np.array(mm.reshape(-1)[s:e])
            del mm
            return a

        return job, torch.from_numpy(np.stack(list(inner.map(one, range(k)))).view(np.int16)).pin_memory()

    t0 = time.time()
    with ThreadPoolExecutor(3) as ex:
        futs = [ex.submit(load, j) for j in jobs[:3]]
        nxt = 3
        for jn in range(len(jobs)):
            job, host = futs[jn].result()
            futs[jn] = None
            if nxt < len(jobs):
                futs.append(ex.submit(load, jobs[nxt]))
                nxt += 1
            ti = job[0]
            x = host.to(dev).view(torch.bfloat16).double()
            d = x - x[ref]
            for p in range(4):
                M[ti, :, p] += (x ** (p + 1)).sum(1).cpu().numpy()
                DM[ti, :, p] += (d ** (p + 1)).sum(1).cpu().numpy()
            if jn % 300 == 0:
                print(f"  {fam} {jn+1}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    np.savez(os.path.join(OUT, f"moments_{fam}{suffix}.npz"), names=np.array(names), order=np.array(order), ref=ref,
             M=M, DM=DM, numel=numel)
    print(f"{fam} moments saved {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    suf = "_root" if "--root" in sys.argv else ""
    for f in [a for a in sys.argv[1:] if not a.startswith("--")]:
        run(f, suf)
