"""Step 5 report for one student: (a) capability contrasts vs unkeyed capabilities and the permutation null,
(b) rank of keyed teacher among 8 teachers (and the 5 outside models) within its capability, (c) dose-response.
usage: summarize.py <id6> <pools-result.json> <null.json> <keys: stat,stat,...> -> markdown on stdout, json next to input."""
import sys, json, glob, numpy as np
P = '/home/ubuntu/studies/weight-genealogy-20261205'
TEACH = ['large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron']
CAPS = ['reasoning', 'math', 'IF', 'agentic']


def main(id6, res_path, null_path, keys):
    r = json.load(open(res_path)); r = r.get('pools', r)
    nul = json.load(open(null_path))
    gt = json.load(open(glob.glob(f'{P}/data/keys/{id6}*')[0]))['ground_truth']
    keyed = {c: [t for t in TEACH if gt[c].get(t)] for c in CAPS}
    out = {'keyed': keyed, 'a': {}, 'b': {}}
    print(f'### {id6}  key: ' + '; '.join(f'{c}: {"+".join(v) or "-"}' for c, v in keyed.items()))
    for k in keys:
        nv = np.array([x[k] for x in nul if x.get(k) is not None and np.isfinite(x[k])])
        cap = {c: r[f'cap|{c}'].get(k) for c in CAPS}
        kc = [c for c in CAPS if keyed[c]]; uc = [c for c in CAPS if not keyed[c]]
        above = sum(all(cap[c] > cap[u] for u in uc) for c in kc) if uc else None
        beyond = sum(cap[c] > nv.max() for c in kc)
        pv = {c: float((nv >= cap[c]).mean()) for c in CAPS}
        out['a'][k] = dict(cap=cap, null_mean=float(nv.mean()), null_sd=float(nv.std()), null_max=float(nv.max()), p=pv,
                           keyed_above_all_unkeyed=above, n_keyed=len(kc), keyed_beyond_null_max=beyond)
        print(f'(a) {k}: ' + ', '.join(f'{c}{"*" if keyed[c] else ""} {cap[c]:+.3f} (p {pv[c]:.3f})' for c in CAPS) +
              f' | null {nv.mean():+.3f}+-{nv.std():.3f} max {nv.max():+.3f} (n {len(nv)}) | keyed above every unkeyed: {above}/{len(kc)}; beyond null max: {beyond}/{len(kc)}')
        rows = []
        for c in CAPS:
            cells = {nm.split('|')[2]: v.get(k) for nm, v in r.items() if nm.startswith(f'cell|{c}|') and v.get(k) is not None}
            tv = sorted(((cells[t], t) for t in TEACH if t in cells), reverse=True)
            ov = [v for s, v in cells.items() if s.startswith('o_')]
            for t in keyed[c]:
                rk = [x[1] for x in tv].index(t) + 1 if t in cells else None
                rows.append(dict(cap=c, teacher=t, value=cells.get(t), rank8=rk, first=tv[0][1],
                                 above_outside=int(sum(cells[t] > o for o in ov)), n_outside=len(ov)))
        out['b'][k] = rows
        top1 = sum(x['rank8'] == 1 for x in rows); top2 = sum((x['rank8'] or 9) <= 2 for x in rows)
        print(f'(b) {k}: keyed first {top1}/{len(rows)}, top-2 {top2}/{len(rows)}; ' +
              '; '.join(f"{x['cap']}/{x['teacher']} {x['value']:+.3f} rank {x['rank8']}/8 (first {x['first']}), above {x['above_outside']}/{x['n_outside']} outside" for x in rows))
    return out


if __name__ == '__main__':
    o = main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(','))
    json.dump(o, open(sys.argv[2].replace('.json', '_summary.json'), 'w'), indent=1, default=float)
