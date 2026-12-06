#!/usr/bin/env python3
"""One-student CPU profile analysis; no keys/models/other checkpoints.
OPENBLAS_NUM_THREADS=1 .venv/bin/python agents/ThinkWeight/wprof_score.py results/ThinkWeight/profvec_5ea7dc.npz
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from wdir_score import CAPS, TEACHERS, digest, dump, group_stats, labels

PRIMARY = 'trace_delta_grid_sq'
SECONDARY = 'trace_fp32_sq'
STAGES = (PRIMARY, SECONDARY, 'trace_bf16_sq', 'trace_grid_sq')
COUNTS = ('trace_tokens', 'trace_input_tokens', 'trace_total_tokens')
DIMS = (24,32,2)


def checked(z,key,shape):
    a = z[key]
    if a.shape!=shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all() or np.any(a<0):
        raise ValueError(f'{key}: expected nonnegative finite {shape}, got {a.shape}')
    return np.asarray(a,dtype=float)


def as_list(x):
    return np.where(np.isfinite(x),x.astype(object),None).tolist()


def stage_summary(energy, ns, ysum):
    # axes for output arrays: fold, cap, source, stage. Energy is ALREADY HT-expanded.
    e = energy.sum(axis=(-3,-2,-1)); e1,e2 = e[...,1],e[...,2]
    out = {'energy_by_step':e.tolist(), 'norm_by_step':np.sqrt(e).tolist(), 'per_denominator':{}}
    for k,n in ns.items():
        with np.errstate(divide='ignore',invalid='ignore'):
            rate = e[...,1:]*1e6/n[...,1:]
            beta = np.log(e2/e1)/np.log(n[...,2]/n[...,1])
            avg = rate.mean(axis=(0,1,2)); est = np.divide(ysum,avg)
        b = beta[np.isfinite(beta)]
        out['per_denominator'][k] = {
            'energy_per_Mtok_steps12':rate.tolist(), 'mean_energy_per_Mtok_steps12':avg.tolist(),
            'alpha_energy_1_to_2':as_list(beta), 'alpha_norm_1_to_2':as_list(beta/2),
            'energy_alpha_median':float(np.median(b)) if b.size else None,
            'norm_alpha_median':float(np.median(b)/2) if b.size else None,
            'finite_growth_pairs':int(b.size),'growth_pairs':int(beta.size),
            'linear_total_Mtok_steps12':as_list(est)}
    return out


def nnfit(x,y):
    w, _ = nnls(x.T,y,maxiter=30*len(x))
    return w


def fit_split(train,test,y,mask,outside):
    """Train/test: per-supervised-token profiles, [source,cap,feature] flattened to [52,D].
    `mask` contains ONLY training features. Fold scale and all fitted parameters frozen before test.
    """
    mass = train[:,mask].sum(axis=1)
    if y[mask].sum()<=0 or np.any(mass<=0):
        raise ValueError('no target energy or zero training mass for a source|cap column')
    train = train/mass[:,None]; test = test/mass[:,None]
    # For conditioning only. Returned residual SSE is always in original target energy units squared.
    scale = np.linalg.norm(y[mask]); truth=y[mask]/scale
    result = {}
    for level in ('source','cell'):
        a,b = (u.reshape(13,4,-1).mean(axis=1) if level=='source' else u for u in (train,test))
        x = a[:,mask]; xt = b[:,~mask]; yt=y[~mask]
        w = nnfit(x,truth)
        pred = (w @ xt)*scale
        ix = np.asarray(outside if level=='source' else [4*i+j for i in outside for j in range(4)])
        nullw = nnfit(x[ix],truth)
        generic = nnfit(x.mean(axis=0,keepdims=True),truth)
        def sse(p):
            return float(np.sum((yt-p)**2))
        # Also fit predeclared outsiders-only and equal-source generic baseline on training features only.
        result[level] = {'shares':(w/w.sum()).tolist() if w.sum()>0 else None,
                         'test_sse':sse(pred), 'test_zero_sse':float(yt@yt),
                         'test_outside_only_sse':sse((nullw@xt[ix])*scale),
                         'test_shared_shape_sse':sse(xt.mean(axis=0)*generic[0]*scale)}
    return result


def summarize_splits(rows,sources,caps):
    keys = {'source':sources,'cell':[s+'|'+c for s in sources for c in caps]}
    out = {}
    for level, names in keys.items():
        records = [r[level] for r in rows]
        shares = np.mean([r['shares'] for r in records],axis=0)
        view = {'shares':dict(zip(names,map(float,shares)))}
        for baseline,key in [('zero','test_zero_sse'),('outside_only','test_outside_only_sse'),('shared_shape','test_shared_shape_sse')]:
            ref = sum(r[key] for r in records)
            view['heldout_skill_vs_'+baseline] = 1-sum(r['test_sse'] for r in records)/ref if ref else None
        if level=='source':
            view['ranks'] = group_stats(shares,sources)
        else:
            m = shares.reshape(13,4)
            view['within_cap'] = {c:group_stats(m[:,j],sources) for j,c in enumerate(caps)}
            view['cap_share'] = dict(zip(caps,map(float,m.sum(axis=0))))
            view['summed_source_share'] = dict(zip(sources,map(float,m.sum(axis=1))))
            view['summed_source_ranks'] = group_stats(m.sum(axis=1),sources)
        out[level] = view
    return out


def crossval(y,panels,sources,caps,axis,width):
    shape = y.shape; groups = np.indices(shape)[axis].ravel()//width
    y = y.reshape(-1); x = panels.swapaxes(1,2).reshape(2,52,-1)
    outside = [i for i,s in enumerate(sources) if s not in TEACHERS]
    runs = []; errors=[]
    for fi,fold in enumerate(('A','B')):
        for g in np.unique(groups):
            try:
                row = fit_split(x[fi],x[1-fi],y,groups!=g,outside)
            except ValueError as exc:
                errors.append({'train_fold':fold,'test_group':int(g),'error':str(exc)})
                continue
            if any(item['shares'] is None for item in row.values()):
                errors.append({'train_fold':fold,'test_group':int(g),'error':'zero NNLS fit; shares undefined'}); continue
            runs.append(dict(train_fold=fold,test_group=int(g),**row))
    # Never improve a rank by dropping a missing source, fold or held-out block.
    if errors:
        return {'available':False,'errors':errors,'completed_splits':len(runs)}
    return {'available':True,'folds':{v:summarize_splits([r for r in runs if r['train_fold']==v],sources,caps) for v in ('A','B')},
            'pooled':summarize_splits(runs,sources,caps),'splits':runs}


def analyze_axis(name,z,y,energy,nt,sources,caps):
    rate = energy[:,:,:,2]/nt[...,2,None,None,None]
    result = {'layer':crossval(y,rate,sources,caps,0,6),'expert':crossval(y,rate,sources,caps,1,8),
              'by_layer_energy_step2':energy[:,:,:,2].sum(axis=(-1,-2)).tolist()}
    # Use the genuine within-projection output-column bands, not projection type as a surrogate.
    if 'endpoint_sq_by_band' in z and name+'_by_band' in z:
        by = checked(z,'endpoint_sq_by_band',DIMS+(2,)); be = checked(z,name+'_by_band',energy.shape+(2,))
        if not np.allclose(by.sum(axis=-1),y,rtol=2e-5,atol=0.) or not np.allclose(be.sum(axis=-1),energy,rtol=2e-5,atol=0.):
            raise ValueError('band energies do not sum to aggregate on matched mask')
        result['column_band'] = crossval(by,be[:,:,:,2]/nt[...,2,None,None,None,None],sources,caps,3,1)
    else:
        result['column_band'] = {'available':False,'reason':'within-projection output-column band data absent'}
    return result


def analyze(path):
    match = re.fullmatch(r'profvec_([A-Za-z0-9_-]+)\.npz',path.name)
    if not match: raise ValueError('expected profvec_<id>.npz')
    sid = match[1]
    with np.load(path,allow_pickle=False) as z:
        sources,caps = labels(z['sources'],13),labels(z['caps'],4)
        if not set(TEACHERS)<=set(sources) or set(caps)!=set(CAPS): raise ValueError('incomplete 13 x 4 panel')
        if not np.array_equal(z['trace_steps'],[0,1,2]): raise ValueError('expected steps 0,1,2')
        proj = labels(z['proj_names'],2)
        if set(proj)!={'down_proj','gate_up_proj'}: raise ValueError('need both projections')
        if 'student' in z and str(z['student'].item())!=sid: raise ValueError('endpoint/filename mismatch')
        ids=z['fold_prompt_ids'].astype(str)
        if ids.shape!=(2,4,2) or set(ids[0].ravel()) & set(ids[1].ravel()) or any(len(set(p))!=2 or not all(i.strip() for i in p) for p in ids.reshape(-1,2)):
            raise ValueError('need two disjoint matched prompt folds, 2 IDs per cap/fold')
        y=checked(z,'endpoint_sq',DIMS); ns={k:checked(z,k,(2,4,13,3)) for k in COUNTS}
        if any(np.any(n[...,0]!=0) or np.any(np.diff(n,axis=-1)<=0) or np.any(n!=np.floor(n)) for n in ns.values()):
            raise ValueError('token counts must be cumulative integers from zero, with positive steps')
        if np.any(ns['trace_tokens']>ns['trace_total_tokens']) or np.any(ns['trace_input_tokens']>ns['trace_total_tokens']):
            raise ValueError('impossible token counts')
        out={'student':sid,'sources':sources,'caps':caps,'trace_steps':[0,1,2],'projections':proj,'prompt_ids':ids.tolist(),
             'endpoint_total_sq':float(y.sum()),'endpoint_by_layer_sq':y.sum(axis=(1,2)).tolist(),
             'counts':{k:n.astype(int).tolist() for k,n in ns.items()},'stages':{},'profiles':{}}
        out['matched_sizes_across_sources'] = {k:bool(np.all(np.ptp(n,axis=2)==0)) for k,n in ns.items()}
        if 'meta_json' in z:
            out['extractor_metadata'] = json.loads(z['meta_json'].item())
        if 'native_block_ids' in z:
            blocks = int(z['native_block_ids'].size)
            out['matched_mask'] = {'sampled_native_blocks':blocks,'sampled_coordinates':32*blocks,
                'full_coordinates':out.get('extractor_metadata',{}).get('restore',{}).get('total',{}).get('words')}
            for key in ('sample_nonzero_count','sample_accepted_count','ht_weight_by_proj'):
                if key in z: out['matched_mask'][key] = z[key].tolist()
        for key in ('prefix_lengths','target_lengths'):
            if key in z: out[key] = z[key].tolist()
        for name in STAGES:
            energy = checked(z,name,(2,4,13,3)+DIMS)
            if name!='trace_grid_sq' and np.any(energy[:,:,:,0]!=0): raise ValueError(f'{name}: nonzero step-0 displacement')
            out['stages'][name] = stage_summary(energy,ns,float(y.sum()))
            if name in (PRIMARY,SECONDARY):
                out['profiles'][name] = analyze_axis(name,z,y,energy,ns['trace_tokens'],sources,caps)
    out['primary'] = {'energy':PRIMARY,'step':2,'shape_score':'profiles/trace_delta_grid_sq/layer/pooled/{source,cell}/shares',
                      'linear_est_Mtok':out['stages'][PRIMARY]['per_denominator']['trace_tokens']['linear_total_Mtok_steps12'][1]}
    out['method'] = {
        'features':'Full-count-expanded sums of squared displacements supplied by writer; no second HT factor. 1536 layer x expert x projection totals, unweighted feature SSE. Primary re-decoded grid-residual change from step zero, FP32 master displacement secondary. All baseline and step energies retained; raw grid_sq can include step-zero offset.',
        'fit':'Independent joint NNLS on 13 equal-cap teacher profiles and all 52 cells. Normalize step-2 energies by known supervised tokens. Give each per-cap column unit L1 mass on TRAIN features and use the same training-fold scales on test. Teacher column is equal mean of its four normalized cap profiles. Shares are fitted coefficients divided by their sum. A split fits A on training features, predicts the omitted features using new B prompt directions with frozen coefficients/scales, then reverses. Primary averages training shares across 4 contiguous six-layer holdouts x 2 prompt folds. Independent sensitivity: 4 blocks of eight expert indices or 2 complete column halves. Test skill = 1 - sum(test SSE)/sum(baseline SSE); outside-only and common shape are fitted on train only. Shares reflect train allocations, not heldout attribution accuracy. Fold reuse of one residual prevents treating them as independent checkpoints.',
        'assumptions':'For cumulative vector updates, squared norms include cross-stream inner products; NNLS on additive energy shapes ignores these. Correlated profiles can exchange coefficients without changing predictions. Positive shares do not count streams, measure tokens or establish provenance.',
        'calibration':'Stage arrays axes [fold,cap,source,step]. Energy units: weight squared. Counts: supervised target, actual forwarded input, total prefix+target. Rates are per 1M counted tokens, not 1M optimizer steps. alpha=log(E2/E1)/log(N2/N1); norm exponent alpha/2; undefined ratios null. Two fresh short steps do not identify long-run growth. Unclipped analytic estimate = endpoint total energy divided by equal-weight mean energy/M-supervised-tokens over 104 step-2 runs. No public constant, no bounds, no conversion from normalized shares. Historical dose conditional on matched sampling mask, training distribution, batch/step counts, optimizer, quantization response and continued linear growth; not identified.'}
    out['input_sha256']=digest(path)
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('input',type=Path); a=ap.parse_args()
    out=analyze(a.input); dst=a.input.with_name(f"wprof_{out['student']}.json"); dump(dst,out)
    print(dst, 'unclipped linear estimate (M target tokens)',out['primary']['linear_est_Mtok'])


if __name__=='__main__':main()
