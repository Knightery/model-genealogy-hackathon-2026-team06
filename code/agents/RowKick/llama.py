"""Steps 3-5 for a Llama-70B student from its own per-row parity counts only (rowpool.py par), no other model.
usage: llama.py <id6> <pools.json> <par.npz> <out.json>
Statistic per pool and binade k: parity contrast C = (even - odd)/(even + odd) summed over the pool's rows;
-ln(C / 0.5) = graded displacement (0.5 = pristine 3:1 comb).  Contrast = stat(marker) - stat(control)
= ln(C_ctl / C_marker); > 0 means the marker rows moved further.  Two controls: the matched one-to-one pool
(pools.py) and a synthetic one (all neutral rows reweighted to the marker pool's (log df bin, rownorm decile)
histogram).  Uncertainty: row bootstrap (B = 1000)."""
import sys, json, glob, numpy as np
sys.path.insert(0, '/home/ubuntu/studies/weight-genealogy-20261205/agents/RowKick')
import pools as PL
P = '/home/ubuntu/studies/weight-genealogy-20261205'
KB = {-8: 4, -7: 5, -6: 6, -5: 7}
B = 1000


def C(E, O):
    return (E - O) / np.maximum(E + O, 1)


def stat(E, O):
    c = C(E, O)
    return -np.log(np.clip(c, 1e-4, None) / 0.5)


def main(id6, pools_path, par_path, out, cap_override=None, only=None):
    z = np.load(par_path); par = z['par'].astype(np.int64); rn = z['rownorm']
    built, meta, X = PL.build('l70', par.shape[0], rn, cap_override=cap_override)   # same seed -> same pools as pools.py
    pools = json.load(open(pools_path)) if pools_path else built
    rng = np.random.default_rng(7)
    E = {k: par[:, b, 0] for k, b in KB.items()}; O = {k: par[:, b, 1] for k, b in KB.items()}
    res = {'counts': {k: [int(E[k].sum()), int(O[k].sum())] for k in KB}, 'pools': {}}
    res['C_all'] = {k: float(C(E[k].sum(), O[k].sum())) for k in KB}
    nV = X['nV']; dall = X['dall']
    redges = np.quantile(rn[:nV][X['ok']], np.linspace(0, 1, 11)[1:-1]); rdec = np.searchsorted(redges, rn[:nV], side='right')
    for nm, ids in pools.items():
        if only and not nm.startswith(only):
            continue
        if nm.startswith('ctl|'):
            continue
        ids = np.array(ids, int)
        r = {'n': len(ids)}
        for k in KB:
            r[f'C{k}'] = float(C(E[k][ids].sum(), O[k][ids].sum())); r[f's{k}'] = float(stat(E[k][ids].sum(), O[k][ids].sum()))
        if ('ctl|' + nm) in pools and len(ids):
            cid = np.array(pools['ctl|' + nm], int)
            bi = rng.integers(0, len(ids), (B, len(ids))); bc = rng.integers(0, len(cid), (B, len(cid)))
            for k in (-7, -6, -5):
                con = stat(E[k][ids].sum(), O[k][ids].sum()) - stat(E[k][cid].sum(), O[k][cid].sum())
                bs = stat(E[k][ids][bi].sum(1), O[k][ids][bi].sum(1)) - stat(E[k][cid][bc].sum(1), O[k][cid][bc].sum(1))
                r[f'con{k}'] = float(con); r[f'se{k}'] = float(bs.std()); r[f'z{k}'] = float(con / bs.std())
            # synthetic control: neutral rows reweighted to the pool's (log2 df quarter-bin, rownorm decile) histogram
            mdf = X['mdf'][nm]; nz = X['neutral'][nm] & X['ok'] & (dall > 0)
            key = (np.floor(4 * np.log2(np.maximum(mdf, 1))).astype(int) * 10 + rdec)
            want = np.bincount(key[ids], minlength=key.max() + 1).astype(float)
            have = np.bincount(key[nz], minlength=key.max() + 1).astype(float)
            w = np.where(nz, want[key] / np.maximum(have[key], 1), 0.0)
            r['syn_cover'] = float(want[have > 0].sum() / want.sum())
            for k in (-7, -6, -5):
                r[f'syn{k}'] = float(stat(E[k][ids].sum(), O[k][ids].sum()) - stat((w * E[k][:nV]).sum(), (w * O[k][:nV]).sum()))
        res['pools'][nm] = r
    if out:
        json.dump(res, open(out, 'w'), indent=0)
    return res


if __name__ == '__main__':
    main(*sys.argv[1:5])
