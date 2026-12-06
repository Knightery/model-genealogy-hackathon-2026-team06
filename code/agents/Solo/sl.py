"""Solo slice helpers (node side). Uniform access to students (one tensor per file) and the
multi-tensor-shard controls, as raw bf16 bit patterns or float32 torch tensors on the GPU."""
import glob
import json
import os

import numpy as np
import torch
import wg

HUB = "/var/cache/genealogy-hackathon/hub"
OUT = "/home/team06/wg/results/Solo"
os.makedirs(OUT, exist_ok=True)
FAM = wg.families()
CONTROLS = {f: v["control"] for f, v in FAM.items() if v.get("control")}
_NP = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "F64": np.float64, "I64": np.int64}
_cidx = {}


def is_control(repo):
    return repo in CONTROLS.values()


def _control_index(repo):
    if repo not in _cidx:
        idx = {}
        for p in sorted(glob.glob(f"{HUB}/models--henryac--{repo}/snapshots/*/weights-*.safetensors")):
            with open(p, "rb") as f:
                h, off = wg._read_header(f)
            for name, v in h.items():
                if name == "__metadata__":
                    continue
                short = name.replace("model.language_model.", "model.")
                idx[short] = (p, off + v["data_offsets"][0], v["dtype"], tuple(v["shape"]), name)
        _cidx[repo] = idx
    return _cidx[repo]


def names(repo):
    if is_control(repo):
        return sorted(_control_index(repo))
    return wg.tensor_names(repo)


def raw(repo, name):
    """(dtype_str, memmap). BF16 -> uint16 bit patterns."""
    if is_control(repo):
        p, off, dt, shape, _ = _control_index(repo)[name]
        return dt, np.memmap(p, dtype=_NP[dt], mode="r", offset=off, shape=shape)
    return wg.load_raw(repo, name)


def gpu(repo, name, dev="cuda", dtype=torch.float32):
    dt, mm = raw(repo, name)
    a = np.asarray(mm)
    if dt == "BF16":
        return torch.from_numpy(a.view(np.int16)).to(dev).view(torch.bfloat16).to(dtype)
    return torch.from_numpy(np.ascontiguousarray(a)).to(dev).to(dtype)


def members(fam, with_control=True):
    m = list(FAM[fam]["members"])
    c = FAM[fam].get("control")
    if with_control and c and c not in m:
        m = [c] + m
    return m


def short(r):
    return r[:6]


def tokenizer_path(repo):
    h = glob.glob(f"{HUB}/models--henryac--{repo}/snapshots/*/tokenizer.json")
    return h[0] if h else None


def auc(score, label):
    """ROC AUC of score for binary label (torch or numpy), ties averaged."""
    from scipy.stats import rankdata
    s = np.asarray(score, dtype=np.float64)
    l = np.asarray(label).astype(bool)
    r = rankdata(s)
    n1 = l.sum()
    n0 = len(l) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[l].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(a, b):
    from scipy.stats import rankdata
    ra = rankdata(np.asarray(a, dtype=np.float64))
    rb = rankdata(np.asarray(b, dtype=np.float64))
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra * rb).sum() / np.sqrt((ra * ra).sum() * (rb * rb).sum()))


def dump(obj, name):
    p = os.path.join(OUT, name)
    with open(p + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(p + ".tmp", p)
    return p
