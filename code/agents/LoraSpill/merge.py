"""Pull part files from the node and merge into results/LoraSpill/spill_<name>.json.
usage: merge.py NAME [--no-pull]"""
import glob
import json
import os
import subprocess
import sys

P = "/home/ubuntu/studies/weight-genealogy-20261205"
R = f"{P}/results/LoraSpill"
name = sys.argv[1]
os.makedirs(R, exist_ok=True)
if "--no-pull" not in sys.argv:
    subprocess.run([f"{P}/bin/node-rsync", "-a", "--exclude", "*.tmp", "gnode:/home/team06/wg/results/LoraSpill/", f"{R}/"], check=True)
out = dict(model=name, lp0=None, adapters={}, seconds={}, train_loss={}, config=None)
for f in sorted(glob.glob(f"{R}/part_{name}_*.json")):
    d = json.load(open(f))
    out["lp0"] = out["lp0"] or d.get("lp0")
    out["config"] = out["config"] or d.get("config")
    out["path"] = d.get("path")
    for k in ("adapters", "seconds", "train_loss"):
        out[k].update(d.get(k, {}))
order = None
if out["lp0"]:
    srcs = sorted(out["lp0"], key=lambda s: (s.startswith("o_"), s))
    T = [s for s in srcs if not s.startswith("o_")]
    caps = ("reasoning", "math", "IF", "agentic")
    order = T + [f"{t}|{c}" for t in T for c in caps] + [s for s in srcs if s.startswith("o_")]
    out["adapters"] = {k: out["adapters"][k] for k in order if k in out["adapters"]}
tmp = f"{R}/spill_{name}.json.tmp"
json.dump(out, open(tmp, "w"))
os.replace(tmp, f"{R}/spill_{name}.json")
print(f"spill_{name}.json: {len(out['adapters'])} adapters: {list(out['adapters'])}")
