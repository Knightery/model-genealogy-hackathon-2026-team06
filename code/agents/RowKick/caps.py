"""Write results/RowKick/caps_<id6>.json = {capability: {contrast, z, null_mean, null_sd, null_max, p}} + statistic.
usage: caps.py <id6> <res.json> <null.json> <con-key> <z-key> <statistic description>"""
import sys, json, numpy as np
CAPS = ['reasoning', 'math', 'IF', 'agentic']
id6, rp, npth, ck, zk, desc = sys.argv[1:7]
r = json.load(open(rp)); r = r.get('pools', r)
nv = np.array([x[ck] for x in json.load(open(npth)) if x.get(ck) is not None and np.isfinite(x[ck])])
out = {'statistic': desc, 'null': f'{len(nv)} pseudo-capability pools (240 prompts permuted into 4 groups of 60, 20 permutations)'}
for c in CAPS:
    v = r[f'cap|{c}']
    out[c] = dict(contrast=v[ck], z=v[zk], null_mean=float(nv.mean()), null_sd=float(nv.std()), null_max=float(nv.max()),
                  p=float((nv >= v[ck]).mean()), z_null=float((v[ck] - nv.mean()) / nv.std()))
json.dump(out, open(f'/home/ubuntu/studies/weight-genealogy-20261205/results/RowKick/caps_{id6}.json', 'w'), indent=1)
print(id6, ' '.join(f"{c} {out[c]['contrast']:+.3g} (z {out[c]['z']:.1f}, p {out[c]['p']:.3f})" for c in CAPS),
      f"| null {nv.mean():+.3g}+-{nv.std():.3g} max {nv.max():+.3g}")
