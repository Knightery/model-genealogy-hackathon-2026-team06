"""Pools for the histogram families (gpt-oss, Gemma; no rownorm matching): real pools + 20 permutation-null
capability pools ('perm<p>|cap|...', 'perm<p>|ctl|cap|...'), each split into 8 disjoint eighths for rowpool.py.
usage: pools_hist.py <tok> <rows> <out.json> [n_perm=20]"""
import sys, json, numpy as np
sys.path.insert(0, '/home/ubuntu/studies/weight-genealogy-20261205/agents/RowKick')
import pools as PL
from llama_null import prompt_ids

tok, R, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 20
pools, meta, _ = PL.build(tok, R)
pid = prompt_ids(); up = np.unique(pid); rng = np.random.default_rng(11)
for p in range(n):
    lab = dict(zip(up, np.array(PL.CAPS)[rng.permutation(len(up)) % 4]))
    pp, _, _ = PL.build(tok, R, cap_override=np.array([lab[x] for x in pid]))
    for nm, v in pp.items():
        if nm.startswith(('cap|', 'ctl|cap|')):
            pools[f'perm{p}|{nm}'] = v
json.dump(PL.eighths(pools), open(out, 'w'))
json.dump(meta, open(out.replace('.json', '_meta.json'), 'w'), indent=0)
print(tok, len(pools), 'pools', sum(len(v) for v in pools.values()), 'rows')
