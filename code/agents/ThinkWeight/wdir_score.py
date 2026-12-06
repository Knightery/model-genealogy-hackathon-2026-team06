#!/usr/bin/env python3
"""CPU-only scorer. No model, labels, other checkpoint, or reference corpus is loaded.

From study root: OPENBLAS_NUM_THREADS=1 .venv/bin/python agents/ThinkWeight/wdir_score.py results/ThinkWeight/wvec_5ea7dc.npz
Flat output wdir_<id>.json has 13 source + 52 source|cap entries. Its sidecar contains
fold-specific fits, an open-set replication gate, nulls, and input QC. Never infer dose
from fitted coefficients. `--synthetic` runs the same pipeline with a planted panel.
"""
import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from scipy.stats import rankdata

TEACHERS = ('large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron')
CAPS = ('reasoning', 'math', 'IF', 'agentic')
METRICS = ('cos', 'nnls_weight')
VIEWS = ('A', 'B', 'pooled')
SEED = 440119
FLIPS = 1999
SHUFFLES = 63
ATOL = 1e-12  # fixed tie tolerance on dimensionless scores; no arbitrary tie breaking


def dump(path, data):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=path.name+'.', suffix='.tmp', delete=False) as f:
        json.dump(data, f, indent=1, allow_nan=False)
        f.write('\n')
    Path(f.name).replace(path)


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def labels(a, n):
    if a.dtype.kind not in 'US' or a.shape != (n,):
        raise ValueError(f'expected {n} string labels')
    v = a.astype(str).tolist()
    if len(set(v)) != n or any(not s.strip() or s.strip() != s or '|' in s for s in v):
        raise ValueError('labels must be unique, nonempty and not contain |')
    return v


def get_panel(z, name, K):
    a = z[name]
    if a.shape == (2, 4, 13, K):
        a = np.swapaxes(a, 1, 2)
    if a.shape != (2, 13, 4, K) or a.dtype.kind != 'f' or not np.isfinite(a).all():
        raise ValueError(f'{name}: expected finite floating [fold,source,cap,K] or [fold,cap,source,K] with K={K}')
    return np.asarray(a, dtype=np.float64).reshape(2, 52, K)


def input_qc(z, K):
    qc = {}
    for key in ('steps', 'tokens', 'flags'):
        if key in z:
            x = z[key]
            if x.shape == (2, 4, 13):
                x = np.swapaxes(x, 1, 2)
            if x.shape != (2, 13, 4) or x.dtype.kind not in 'iu' or not (np.all(x == 0) if key == 'flags' else np.all(x > 0)):
                raise ValueError(f'incomplete/malformed training panel: {key}')
            qc[key] = x.tolist()
    if 'coord_ids' in z:
        x = z['coord_ids']
        if x.shape != (K,) or x.dtype.kind not in 'iu' or x.min() < 0 or np.unique(x).size != K:
            raise ValueError('coord_ids must be K distinct nonnegative native coordinates')
    qc['prompt_disjoint_verified'] = 'fold_prompt_ids' in z
    if qc['prompt_disjoint_verified']:
        ids = z['fold_prompt_ids']
        if ids.ndim != 3 or ids.shape[:2] != (2, 4) or not ids.shape[2] or ids.dtype.kind not in 'US':
            raise ValueError('fold_prompt_ids must be [2,4,n] strings shared across sources')
        ids = ids.astype(str)
        for p in ids.reshape(8, -1):
            if any(not s.strip() for s in p) or len(set(p)) != len(p):
                raise ValueError('missing/repeated within-cap prompt ID')
        if set(ids[0].ravel()) & set(ids[1].ravel()):
            raise ValueError('prompt IDs overlap between folds')
        qc['fold_prompt_ids'] = ids.tolist()
    block = z['block'] if 'block' in z else z['block_ids'] if 'block_ids' in z else None
    if block is not None:
        if block.shape != (K,) or block.dtype.kind not in 'iu' or ('block_ids' in z and not np.array_equal(block, z['block_ids'])):
            raise ValueError('expected consistent integer block IDs on target coordinates')
        bid, block = np.unique(block, return_inverse=True)
        qc['block_sizes'] = dict(zip(map(str, bid), map(int, np.bincount(block))))
    return qc, block


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(n == 0) or not np.isfinite(n).all():
        raise ValueError('undefined direction: zero or nonfinite norm')
    return x/n


def designs(panel):
    # Do not downweight or discard unchanged coordinates; use the same Euclidean metric everywhere.
    cells = unit(panel)
    pooled = unit(cells[0]+cells[1])
    groups = []
    for c in (cells[0], cells[1], pooled):
        teachers = unit(c.reshape(13, 4, -1).mean(axis=1))
        groups.append((teachers, c))
    return groups


def fit(x, r):
    c = x @ r
    w, resid = nnls(x.T, r, maxiter=20*len(x))
    gram = x @ x.T
    eig = np.linalg.eigvalsh(gram)
    tol = eig[-1]*len(x)*np.finfo(float).eps
    return c, w, {'unexplained_energy_fraction':float(resid**2),
                  'max_abs_pair_cos':float(np.abs(gram-np.diag(np.diag(gram))).max()),
                  'gram_rank_at_fp64_tol':int((eig>tol).sum()),
                  'design_condition':float(np.sqrt(eig[-1]/eig[0])) if eig[0] > tol else None}


def conservative_rank(v, x):
    """Worst position in a numerical tie; a tied first is NOT a unique top-1."""
    return int(np.sum(np.asarray(v) >= x-ATOL))


def group_stats(values, names):
    outside = [i for i, s in enumerate(names) if s not in TEACHERS]
    inside = [i for i, s in enumerate(names) if s in TEACHERS]
    v = np.asarray(values)
    om = float(v[outside].max())
    return {'rank13':{s:conservative_rank(v, x) for s, x in zip(names, v)},
            'rank8':{names[i]:conservative_rank(v[inside], v[i]) for i in inside},
            'outside_max':om, 'outside_argmax':[names[i] for i in outside if v[i] >= om-ATOL],
            'listed_above_outside':[names[i] for i in inside if v[i] > om+ATOL]}


def by_group(flat, names, caps):
    out = {}
    for metric in METRICS:
        out[metric] = {'source':group_stats([flat[s][metric] for s in names], names),
                       'within_cap':{c:group_stats([flat[s+'|'+c][metric] for s in names], names) for c in caps}}
    return out


def scores(panel, r, names, caps):
    mats = designs(panel)
    labels_all = names + [s+'|'+c for s in names for c in caps]
    scores_by_view, views = {}, {}
    for v, pair in zip(VIEWS, mats):
        values, quality = [], {}
        for level, x in zip(('source', 'cell'), pair):
            cos, w, quality[level] = fit(x, r)
            values.extend({'cos':float(a), 'nnls_weight':float(b)} for a, b in zip(cos,w))
        table = dict(zip(labels_all, values, strict=True))
        scores_by_view[v] = table
        views[v] = {'fit':quality, 'ranks_and_outside':by_group(table, names, caps)}
        if v != 'pooled':
            views[v]['scores'] = table
    return scores_by_view, views, mats


def replication(mats, tables, names, caps):
    labels_all = names + [s+'|'+c for s in names for c in caps]
    dc = np.concatenate([np.einsum('ij,ij->i', x,y) for x,y in zip(mats[0],mats[1])])
    def rho(keys, metric):
        a,b = [rankdata([tables[v][k][metric] for k in keys]) for v in ('A','B')]
        return float(np.corrcoef(a,b)[0,1]) if np.ptp(a) and np.ptp(b) else None
    return {'A_B_direction_cos':dict(zip(labels_all,map(float,dc))),
            'A_B_rank_spearman':{m:{'source':rho(names,m), 'within_cap':{c:rho([s+'|'+c for s in names],m) for c in caps}} for m in METRICS}}


def nulls(mats, r, block, names, caps):
    """Same randomized residual for all columns AND both folds; no teacher-label permutations.
    min(A,B) is one replication statistic, not a product of independent p-values.
    """
    labels_all = names + [s+'|'+c for s in names for c in caps]
    if block is None:
        return {'available':False,'reason':'no block IDs; no IID-coordinate replacement null'}, {}
    a,b = [np.concatenate(pair) for pair in mats[:2]]
    obs = np.minimum(a@r, b@r)
    n = int(block.max()+1)
    # Dot products decompose by block, so thousands of replicated sign flips only need tiny matrix multiplies.
    sign_rng, perm_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(2)]
    signs = sign_rng.choice([-1., 1.], size=(FLIPS,n))
    def sign_scores(x):
        contrib = np.stack([np.bincount(block, weights=row*r, minlength=n) for row in x])
        return signs@contrib.T
    sf = np.minimum(sign_scores(a), sign_scores(b))
    # Separately shuffle coordinates within each block, preserving the full value histogram there.
    idx = np.argsort(block, kind='stable')
    groups = np.split(idx, np.flatnonzero(np.diff(block[idx]))+1)
    sh = []
    for start in range(0, SHUFFLES, 8):
        y = np.empty((min(8, SHUFFLES-start), len(r)))
        for row in y:
            for ix in groups:
                row[ix] = perm_rng.permutation(r[ix])
        sh.append(np.minimum(a@ y.T, b@ y.T).T)
    ws = np.concatenate(sh)
    result = {'available':True,'seed':SEED,'n_blocks':n,
              'statistic':'min(cos_A,cos_B); one common resampling of r across all columns/folds. Max over 13 sources or over 52 cells, separately. One-sided +1 Monte Carlo p. Descriptive, conditional on block symmetry/exchangeability; the folds share r.'}
    sign_p = {}
    for key, draws in [('block_sign_flip',sf), ('within_block_coordinate_shuffle',ws)]:
        item = {'draws':len(draws)}
        for kind, sl in [('source',slice(0,13)),('cell',slice(13,None))]:
            mx = draws[:,sl].max(axis=1)
            vals = obs[sl]; labs = labels_all[sl]
            p = (1+(mx[:,None]>=vals[None,:]-ATOL).sum(axis=0))/(1+len(draws))
            item[kind] = {'null_max_q50_q95_q99':np.quantile(mx,[.5,.95,.99]).tolist(),
                          'max_adjusted_p':dict(zip(labs,map(float,p)))}
            if key=='block_sign_flip':
                sign_p.update(zip(labs,map(float,p)))
        result[key] = item
    return result, sign_p


def open_gate(tables, views, p, names, caps, verified):
    # No public key consulted. Allow *no* candidates, and test all cells, not a pooled-source proxy.
    source, cell = [], []
    for s in names:
        if s not in TEACHERS:
            continue
        for c in (None,*caps):
            key = s if c is None else s+'|'+c
            if not verified or p.get(key,1.) > .05:
                continue
            for v in ('A','B'):
                rank = views[v]['ranks_and_outside']['cos']
                g = rank['source'] if c is None else rank['within_cap'][c]
                if tables[v][key]['cos'] <= 0 or s not in g['listed_above_outside'] or g['rank13'][s] > (3 if c is None else 1):
                    break
            else:
                (source if c is None else cell).append(key)
    return {'rule':'Positive cosine AND strictly above five outsides AND rank13 <=3 for source or unique rank13=1 within cap for cell, separately in A and B. Also verified disjoint prompt IDs and block-sign-flip max-adjusted p<=0.05 in respective family (13 or 52). No labels. NNLS secondary, never a rescue. Empty lists mean abstain.',
            'source_pass':source, 'cell_pass':cell}


def run(path, out=None):
    m = re.fullmatch(r'wvec_([A-Za-z0-9_-]+)\.npz',path.name)
    if not m:
        raise ValueError('expected filename wvec_<id>.npz')
    sid = m[1]; out = path.parent if out is None else out
    with np.load(path, allow_pickle=False) as z:
        r = z['residual'].astype(np.float64)
        if r.ndim!=1 or not len(r) or not np.isfinite(r).all():
            raise ValueError('expected finite residual vector')
        names = labels(z['sources'],13); caps = labels(z['caps'],4)
        if not set(TEACHERS).issubset(names) or set(caps)!=set(CAPS):
            raise ValueError('need all eight listed + five other sources, on all four caps')
        K = len(r); qc,block = input_qc(z,K)
        qc.update(K=K, residual_nonzero=int(np.count_nonzero(r)), residual_l2=float(np.linalg.norm(r)))
        r = unit(r)
        d = get_panel(z,'delta',K)
        qc['delta_l2_fold_source_cap'] = np.linalg.norm(d, axis=-1).reshape(2,13,4).tolist()
        tables, views, mats = scores(d,r,names,caps); del d
        replica = replication(mats,tables,names,caps)
        null,p = nulls(mats,r,block,names,caps); del mats
        gate = open_gate(tables,views,p,names,caps,qc['prompt_disjoint_verified'])
        baselines = {}
        def baseline(tag, x):
            if np.any(np.linalg.norm(x,axis=-1)==0):
                baselines[tag] = {'available':False, 'reason':'one or more all-zero directions; balanced panel undefined'}
                return
            vals, diagnostics, _ = scores(x,r,names,caps)
            baselines[tag] = {'available':True, 'pooled':vals['pooled'], 'views':diagnostics}
        if 'raw_grad' in z:
            x = get_panel(z,'raw_grad',K); x *= -1
            baseline('minus_raw_first_NLL_gradient', x)
            np.sign(x,out=x); baseline('minus_sign_first_gradient_Adam_eps0', x); del x
        else:
            baselines['minus_raw_first_NLL_gradient'] = baselines['minus_sign_first_gradient_Adam_eps0'] = {'available':False,'reason':'no raw_grad panel'}
        if 'fisher' in z:
            baseline('signed_fisher_descent', get_panel(z,'fisher',K))
        else:
            baselines['signed_fisher_descent'] = {'available':False,'reason':'no signed Fisher-preconditioned descent panel; a squared minibatch gradient is not a Fisher estimate'}
    out.mkdir(parents=True,exist_ok=True)
    scorepath = out/f'wdir_{sid}.json'
    dump(scorepath,tables['pooled'])
    diag = {'id':sid, 'sources':names, 'caps':caps, 'input_sha256':digest(path), 'scores_sha256':digest(scorepath),
            'method':'Same K coordinates including zeros, uniform coordinate weight, no centering, whitening, or residual-dependent screening. y=r/||r||. u_fc=delta_fc/||delta_fc|| independently for each fold/source/cap. Pooled cell direction unit(u_A+u_B). For each view, teacher column is unit(mean of its four unit cap columns): equal contributions tied within teacher. Cos = column dot y. Separate joint no-intercept NNLS min ||y-Xw||_2 for 13 teacher columns and ALL 52 cell columns. No teacher preselection; fold A/B refits use identical r and different prompt directions. Coefficients on unit columns are dimensionless projection weights, not mixture proportions or doses; collinearity makes allocations unstable or nonunique. All ranks worst rank within 1e-12; ties never force a winner. Pooled ranks descriptive; gate uses A and B separately.',
            'qc':qc,'views':views,'replication':replica,'null':null,'open_gate':gate,'baselines':baselines}
    dump(out/f'wdir_{sid}_diagnostics.json',diag)
    return tables['pooled'],diag


def synthetic():
    """Planted three source/cap directions using disjoint prompt draws; also check a strict outside win, sign and tie handling."""
    rng = np.random.default_rng(9331); K = 1536
    src = list(TEACHERS)+[f'outside{i}' for i in range(5)]
    x = np.linalg.qr(rng.normal(size=(K,52)))[0].T.reshape(13,4,K)
    planted = [(0,0),(2,1),(3,2)]
    ids = np.array([[[f'{fold}_{c}_{i}' for i in range(3)] for c in CAPS] for fold in ('A','B')])
    delta = np.stack([x+.002*rng.normal(size=x.shape) for _ in range(2)]) * rng.uniform(.2,2,(2,13,4,1))
    base = dict(delta=delta,raw_grad=-delta,sources=src,caps=CAPS,block=np.arange(K)%24,fold_prompt_ids=ids)
    key = {src[i]+'|'+CAPS[j] for i,j in planted}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'wvec_synthetic.npz'
        for target,expected in [('planted',key),('outside_only',set())]:
            r = sum(x[i,j] for i,j in planted) if target=='planted' else x[-1,-1]
            np.savez(path,residual=r,**base)
            table,d = run(path)
            assert set(d['open_gate']['cell_pass']) == expected
            assert len(table)==65 and all(set(row)==set(METRICS) for row in table.values())
            for k in key if target=='planted' else [src[-1]+'|'+CAPS[-1]]:
                assert table[k]['nnls_weight'] > .4 and table[k]['cos'] > .4
            assert d['baselines']['minus_raw_first_NLL_gradient']['pooled'] == table
            print(target, 'cell gate:',d['open_gate']['cell_pass'],'source gate:',d['open_gate']['source_pass'])
    assert conservative_rank([0.,0.,0.],0.) == 3


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input',nargs='?',type=Path); ap.add_argument('--out-dir',type=Path)
    ap.add_argument('--synthetic',action='store_true'); args = ap.parse_args()
    if args.synthetic and args.input is None:
        synthetic(); return
    if args.input is None or args.synthetic:
        ap.error('supply either wvec_<id>.npz or --synthetic')
    _,diag = run(args.input,args.out_dir)
    print(diag['id'], 'source pass:',diag['open_gate']['source_pass'],'cell pass:',diag['open_gate']['cell_pass'])


if __name__=='__main__':
    main()
