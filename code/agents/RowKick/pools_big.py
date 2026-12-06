"""Bigger capability pools for the histogram families (fit3 needs ~2000+ rows): capability markers = top 3000 tokens
by log-odds z (z > 1, >= 5 teacher docs), matched controls as in pools.py; the same 20 permuted-prompt nulls.
Only cap pools are written (each split into eighths).  usage: pools_big.py <tok> <rows> <out.json>"""
import sys, json, numpy as np
sys.path.insert(0, '/home/ubuntu/studies/weight-genealogy-20261205/agents/RowKick')
import pools as PL
from llama_null import prompt_ids
PL.N_CAP, PL.CAP_ZMIN, PL.MIN_D_CAP = 3000, 1.0, 5
tok, R, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
keep = lambda nm: nm.startswith(('cap|', 'ctl|cap|'))
pools, meta, _ = PL.build(tok, R)
pools = {k: v for k, v in pools.items() if keep(k)}
pid = prompt_ids(); up = np.unique(pid); rng = np.random.default_rng(11)
for p in range(20):
    lab = dict(zip(up, np.array(PL.CAPS)[rng.permutation(len(up)) % 4]))
    pp, _, _ = PL.build(tok, R, cap_override=np.array([lab[x] for x in pid]))
    pools.update({f'perm{p}|{k}': v for k, v in pp.items() if keep(k)})
json.dump(PL.eighths(pools), open(out, 'w'))
print(tok, {k: len(v) for k, v in pools.items() if not k.startswith('perm')}, np.mean([len(v) for k, v in pools.items() if k.startswith('perm')]))
