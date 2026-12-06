"""Print the teacher-level gain table (per token, averaged over capabilities) and timing from spill_<name>.json.
usage: table.py NAME"""
import json
import sys

import numpy as np

P = "/home/ubuntu/studies/weight-genealogy-20261205"
d = json.load(open(f"{P}/results/LoraSpill/spill_{sys.argv[1]}.json"))
caps = ("reasoning", "math", "IF", "agentic")
lp0 = d["lp0"]
srcs = sorted(lp0, key=lambda s: (s.startswith("o_"), s))
T = [s for s in srcs if not s.startswith("o_")]


def gain(ad, s):
    return np.mean([(d["adapters"][ad][s][c]["lp"] - lp0[s][c]["lp"]) / lp0[s][c]["n_tokens"] for c in caps])


rows = [a for a in T + [s for s in srcs if s.startswith("o_")] if a in d["adapters"]]
print("| adapter \\ scored | " + " | ".join(srcs) + " |")
print("|---" * (len(srcs) + 1) + "|")
for a in rows:
    print(f"| {a} | " + " | ".join(f"{gain(a, s):+.3f}" for s in srcs) + " |")
sec = [v for k, v in d["seconds"].items() if not k.startswith("_")]
print(f"\nadapters {len(d['adapters'])}; seconds/adapter mean {np.mean(sec):.1f} min {min(sec):.0f} max {max(sec):.0f}; lp0 {d['seconds'].get('_lp0')}s")
tc = [k for k in d["adapters"] if "|" in k]
if tc:
    dl = [d["train_loss"][k][0] - d["train_loss"][k][-1] for k in tc]
    print(f"teacher|cap: steps {sorted(set(len(d['train_loss'][k]) for k in tc))}, train-loss drop first->last step mean {np.mean(dl):.3f} min {min(dl):.3f}")
    own = [np.mean([(d["adapters"][k][k.split('|')[0]][c]["lp"] - lp0[k.split('|')[0]][c]["lp"]) / lp0[k.split('|')[0]][c]["n_tokens"] for c in caps if c == k.split('|')[1]]) for k in tc]
    print(f"teacher|cap own-cell held-out gain/tok mean {np.mean(own):+.3f} min {min(own):+.3f}")
