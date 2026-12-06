"""Shared weight-access helpers for the weight-genealogy study.

Student repos (henryac/<32-hex id>) store ONE tensor per file: weights-NNNNN.safetensors, bf16.
Identical tensors in two checkpoints therefore have identical LFS oids (sha256): `tree(repo)` gives
that comparison for free, with zero downloads.  The three in-set "base" controls use a different
layout (few big shards, many tensors per file) -> use `remote_header` / `remote_tensor` for them.

Resolution order for a file: local HF hub snapshots (node) -> project cache -> read-only caches
of earlier sessions -> download from the Hub into the project cache (keyed by LFS oid, atomic).

Import:  sys.path.insert(0, "<project>/lib"); import wg
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import struct
import threading
import time

import numpy as np
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CACHE = os.environ.get("WG_CACHE", os.path.join(DATA, "cache"))
ALT_CACHES = [p for p in os.environ.get("WG_ALT_CACHES", "/tmp/gen/cache").split(":") if p]
HUB_DIRS = [
    p
    for p in os.environ.get(
        "WG_HUB_DIRS",
        os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub"),
    ).split(":")
    if p
]
ORG = "henryac"
BASE_URL = "https://huggingface.co"
os.makedirs(CACHE, exist_ok=True)

# ----------------------------------------------------------------------------- metadata


def _json(path):
    with open(path) as f:
        return json.load(f)


def families() -> dict:
    """family -> {"arch", "members": [ids], "control": id|None, "public": {id: key}, ...}."""
    return _json(os.path.join(DATA, "families.json"))


def family_of(repo: str) -> str:
    for name, fam in families().items():
        if repo in fam["members"] or repo == fam.get("control"):
            return name
    raise KeyError(repo)


def resolve(prefix: str) -> str:
    """Expand a unique id prefix (e.g. 'd0f25b') to the full 32-hex repo id."""
    hits = sorted(
        {
            m
            for fam in families().values()
            for m in fam["members"] + ([fam["control"]] if fam.get("control") else [])
            if m.startswith(prefix)
        }
    )
    if len(hits) != 1:
        raise KeyError(f"{prefix!r} -> {hits}")
    return hits[0]


def keys() -> dict:
    """Public answer keys: id -> {"ground_truth": {cap: {teacher: 0/1}}, "token_ground_truth": {cap: {teacher: Mtok}}}."""
    return {os.path.basename(p)[:-5]: _json(p) for p in sorted(glob.glob(os.path.join(DATA, "keys", "*.json")))}


def key_nonzero(repo: str) -> dict:
    """{(capability, teacher): million tokens} for a public student ({} for controls)."""
    k = keys()[repo]["token_ground_truth"]
    return {(c, t): v for c, row in k.items() for t, v in row.items() if v}


_tree_cache: dict = {}


def tree(repo: str) -> dict:
    """path -> (size_bytes, lfs_sha256_or_None) for every file of the repo's main branch."""
    if repo not in _tree_cache:
        p = os.path.join(DATA, "tree", f"{repo}.json")
        if not os.path.exists(p):
            r = get(f"{BASE_URL}/api/models/{ORG}/{repo}/tree/main?recursive=1&limit=1000")
            items = r.json()
            assert len(items) < 1000, "paginate me"
            with open(p + ".tmp", "w") as f:
                json.dump(items, f)
            os.replace(p + ".tmp", p)
        _tree_cache[repo] = {e["path"]: (e["size"], (e.get("lfs") or {}).get("oid")) for e in _json(p)}
    return _tree_cache[repo]


def weight_files(repo: str) -> list:
    return sorted(p for p in tree(repo) if p.startswith("weights-") and p.endswith(".safetensors"))


_idx_cache: dict = {}


def name2file(repo: str) -> dict:
    """tensor name -> file name.  Uses the repo's model.safetensors.index.json when it exists,
    else (repos without an index: non-challenge G12 checkpoints, all L70) reads every file header
    once and caches the result under data/idx/."""
    if repo in _idx_cache:
        return _idx_cache[repo]
    p = os.path.join(DATA, "idx", f"{repo}.json")
    if not os.path.exists(p):
        if "model.safetensors.index.json" in tree(repo):
            wm = get(url_of(repo, "model.safetensors.index.json")).json()["weight_map"]
        else:
            wm = {}
            for fn in weight_files(repo):
                h, _ = header(repo, fn)
                for name in h:
                    if name != "__metadata__":
                        wm[name] = fn
        with open(p + ".tmp", "w") as f:
            json.dump({"weight_map": wm}, f)
        os.replace(p + ".tmp", p)
    _idx_cache[repo] = _json(p)["weight_map"]
    return _idx_cache[repo]


def tensor_names(repo: str) -> list:
    return sorted(name2file(repo))


def oid(repo: str, name: str):
    """LFS sha256 of the file holding tensor `name` (one tensor per file in student repos)."""
    return tree(repo)[name2file(repo)[name]][1]


# ----------------------------------------------------------------------------- transport

_sess = threading.local()


def _session():
    if not hasattr(_sess, "s"):
        _sess.s = requests.Session()
        tok = os.environ.get("HF_TOKEN")
        if tok:
            _sess.s.headers["Authorization"] = f"Bearer {tok}"
    return _sess.s


class _RateLimiter:
    def __init__(self, per_sec):
        self.dt, self.lock, self.next = 1.0 / per_sec, threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            t = max(now, self.next)
            self.next = t + self.dt
        if t > now:
            time.sleep(t - now)


_RL = _RateLimiter(float(os.environ.get("WG_REQ_PER_SEC", "4")))


def url_of(repo: str, fn: str, org: str = ORG) -> str:
    return f"{BASE_URL}/{org}/{repo}/resolve/main/{fn}"


def get(url, headers=None, stream=False, tries=8):
    last = None
    for attempt in range(tries):
        _RL.wait()
        try:
            r = _session().get(url, headers=headers or {}, timeout=300, stream=stream)
        except requests.RequestException as e:  # network hiccup: back off and retry
            last = e
            time.sleep(2 + 2 * attempt)
            continue
        if r.status_code == 429:
            time.sleep(min(float(r.headers.get("retry-after", "20")), 120) + 1)
            continue
        if r.status_code >= 500:
            last = RuntimeError(f"{r.status_code} {url}")
            time.sleep(2 + 2 * attempt)
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"failed {url}: {last}")


def local_path(repo: str, fn: str):
    """Path of an already-present copy of the file (hub snapshot or any cache), else None."""
    for hub in HUB_DIRS:
        hits = glob.glob(os.path.join(hub, f"models--{ORG}--{repo}", "snapshots", "*", fn))
        if hits:
            return hits[0]
    o = tree(repo)[fn][1]
    if o:
        for c in [CACHE] + ALT_CACHES:
            p = os.path.join(c, o)
            if os.path.exists(p):
                return p
    return None


def fetch(repo: str, fn: str) -> str:
    """Local path of the file, downloading it (streamed, atomic) into the project cache if needed."""
    p = local_path(repo, fn)
    if p:
        return p
    o = tree(repo)[fn][1] or hashlib.sha1(f"{repo}/{fn}".encode()).hexdigest()
    p = os.path.join(CACHE, o)
    tmp = f"{p}.tmp{os.getpid()}_{threading.get_ident()}"
    r = get(url_of(repo, fn), stream=True)
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(1 << 22):
            f.write(chunk)
    os.replace(tmp, p)
    return p


# ----------------------------------------------------------------------------- tensors

_NP = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "F64": np.float64, "I64": np.int64}


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Exact widening of raw bf16 bit patterns (uint16) to float32."""
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _read_header(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return json.loads(f.read(n)), 8 + n


def header(repo: str, fn: str):
    """(safetensors header dict, data offset) of a file; a ranged read when the file is not local."""
    p = local_path(repo, fn)
    if p:
        with open(p, "rb") as f:
            return _read_header(f)
    u = url_of(repo, fn)
    n = struct.unpack("<Q", get(u, headers={"Range": "bytes=0-7"}).content[:8])[0]
    return json.loads(get(u, headers={"Range": f"bytes=8-{8 + n - 1}"}).content), 8 + n


def load_raw(repo: str, name: str):
    """(dtype_str, read-only memmap) of a tensor in a one-tensor-per-file student repo.
    For BF16 the memmap is uint16 bit patterns: equality tests and ULP arithmetic are exact on it."""
    fn = name2file(repo)[name]
    p = fetch(repo, fn)
    with open(p, "rb") as f:
        h, off = _read_header(f)
    v = h[name]
    mm = np.memmap(p, dtype=_NP[v["dtype"]], mode="r", offset=off + v["data_offsets"][0], shape=tuple(v["shape"]))
    return v["dtype"], mm


def load(repo: str, name: str) -> np.ndarray:
    """Tensor as float32 (bf16 widened exactly)."""
    dt, mm = load_raw(repo, name)
    return bf16_to_f32(np.asarray(mm)) if dt == "BF16" else np.asarray(mm, dtype=np.float32)


def remote_tensor(repo: str, fn: str, name: str, org: str = ORG, hdr=None) -> np.ndarray:
    """One tensor out of a multi-tensor shard via HTTP range (controls, or any public Hub repo:
    pass org='google' etc. and the shard file name).  Cached under the project cache."""
    key = hashlib.sha1(f"{org}/{repo}/{fn}/{name}".encode()).hexdigest()
    p = os.path.join(CACHE, "rt_" + key)
    u = url_of(repo, fn, org)
    if hdr is None:
        n = struct.unpack("<Q", get(u, headers={"Range": "bytes=0-7"}).content[:8])[0]
        hdr = (json.loads(get(u, headers={"Range": f"bytes=8-{8 + n - 1}"}).content), 8 + n)
    h, off = hdr
    v = h[name]
    s, e = v["data_offsets"]
    if not os.path.exists(p):
        tmp = f"{p}.tmp{os.getpid()}_{threading.get_ident()}"
        r = get(u, headers={"Range": f"bytes={off + s}-{off + e - 1}"}, stream=True)
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
        os.replace(tmp, p)
    raw = np.fromfile(p, dtype=_NP[v["dtype"]]).reshape(v["shape"])
    return bf16_to_f32(raw) if v["dtype"] == "BF16" else raw.astype(np.float32)


def free_gb(path: str = None) -> float:
    st = os.statvfs(path or CACHE)
    return st.f_bavail * st.f_frsize / 1e9
