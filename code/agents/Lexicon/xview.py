import json, sys, numpy as np
import lexlib as L
T = sys.argv[1]
pairs = sys.argv[2:]
X = json.load(open(f"{L.R}/xfam_{T}.json"))
for p in pairs:
    d = X["pairs"][p]
    C, Z = np.array(d["C"]), np.array(d["z"])
    print(f"=== {p} n={d['n_tokens']}  (C x100 / z)")
    print(" " * 22 + " ".join(f"{c[-13:]:>13s}" for c in d["cols"]))
    for i, r in enumerate(d["rows"]):
        print(f"{r[-22:]:>22s}" + " ".join(f"{100*C[i,j]:6.1f}/{Z[i,j]:5.0f}" for j in range(len(d["cols"]))))
