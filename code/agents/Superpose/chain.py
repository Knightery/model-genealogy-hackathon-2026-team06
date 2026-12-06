"""Physical G12 chain diagnostics. Run with .venv/bin/python agents/Superpose/chain.py
(or --prior9 for a separately named, nine-matrix interim analysis). No raw-checkpoint
noise correction, model execution, or hidden-node inference in the strict analysis.
"""
import argparse
from itertools import permutations
import json
from pathlib import Path
import re

import numpy as np

from geometry import layout

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/Superpose'
ORDERS = list(permutations(range(4)))


def summary(v):
    v = np.asarray(v, dtype=float)
    return dict(n=len(v), min=v.min(), median=np.median(v), max=v.max(), mean=v.mean()) if len(v) else dict(n=0)


def mag(a, g):
    a = np.atleast_2d(a)
    return np.sqrt(np.maximum(0, ((a @ g) * a).sum(axis=1)))


def cosine(a, b, g):
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    return (a @ g @ b.T) / np.outer(mag(a, g), mag(b, g))


def partial(x, y, z):
    """r(x,y|z), arguments are r_xy, r_xz, r_yz."""
    return (x-y*z) / np.sqrt((1-y*y)*(1-z*z))


def best_match(x, y, g):
    m = cosine([v[0] for v in x], [v[0] for v in y], g)
    return max(ORDERS, key=lambda p: m[np.arange(4), p].sum())


def project(x, b, g):
    b = np.atleast_2d(b)
    coeff = np.linalg.lstsq(b @ g @ b.T, b @ g @ x, rcond=1e-12)[0]
    ratio = mag(x-coeff@b, g)[0] / mag(x, g)[0]
    return dict(coefficients=coeff, residual_norm_fraction=ratio, energy_explained=1-ratio**2)


def first_residual(x, y, train_g, t):
    """Scale x's first by its cross-hub loading (not its noisy self-projection)."""
    w = x[t] @ train_g @ y[0] / (x[0] @ train_g @ y[0])
    return x[t] - w*x[0], w


def row_diag(row, rank_idx):
    v = row.get(rank_idx)
    null = {k:x for k,x in row.items() if k != rank_idx}
    return dict(matched=v, unmatched_by_chain=null, null=summary(list(null.values())),
                rank_desc=1+sum(x>=v for x in null.values()) if v is not None else None,
                matched_minus_largest_mismatch=v-max(null.values()) if v is not None and null else None)


def contrast_by_depth(x, others, m, tags, g, cumulative=False):
    others = [o.cumsum(0) for o in others] if cumulative else others
    return [row_diag({tag:float(cosine(x, y[d], g)[0,0]) for tag,y in zip(tags,others) if d<len(y)},tags[m])
            for d in range(max(map(len,others)))]


def exact_assignment(x, y, g):
    """Both lists ordered by the reference matching; change only the partner."""
    M = cosine(x, y, g); n = len(M); obs = M.trace()/n
    vals = np.array([M[np.arange(n), p].mean() for p in permutations(range(n))]); off=M[~np.eye(n,dtype=bool)]
    return dict(n_pairs=n, matched=summary(M.diagonal()), mismatched=summary(off), mean_matched=obs,
                row_wins=int(np.sum(np.diag(M)[:,None]>np.where(np.eye(n,dtype=bool),-np.inf,M),axis=1).tolist().count(n)) if n>1 else None,
                n_assignments=len(vals), n_ge=int(np.sum(vals>=obs-1e-12)), fraction_ge=float(np.mean(vals>=obs-1e-12)), matrix=M)


def permutation_panel(groups, g, train_g):
    # Match on training first edges, without using the test statistic to select a partner.
    left, right = groups; order = best_match(left,right,train_g); right=[right[i] for i in order]
    tests={}
    for s in range(max(map(len,left))):
        for t in range(max(map(len,right))):
            ix=[i for i,(x,y) in enumerate(zip(left,right)) if s<len(x) and t<len(y)]
            if not ix: continue
            a=[left[i][s] for i in ix]; b=[right[i][t] for i in ix]; k=f'{s+1}:{t+1}'
            tests[k]=dict(pair_indices=ix, raw=exact_assignment(a,b,g),
                          cumulative=exact_assignment([left[i][:s+1].sum(0) for i in ix], [right[i][:t+1].sum(0) for i in ix],g))
            if s and t:
                a=[first_residual(left[i],right[i],train_g,s)[0] for i in ix]
                b=[first_residual(right[i],left[i],train_g,t)[0] for i in ix]
                tests[k]['residual_after_crosshub_first']=exact_assignment(a,b,g)
    return dict(training_match=order, tests=tests)


def depth_report(x, t, others, m, tags, g):
    v=x[t]; y=others[m]; cond={}
    for tag,z in zip(tags,others):
        if len(z)<2: continue
        r1,r2=cosine(v,z[:2],g)[0]; r12=cosine(z[0],z[1],g)[0,0]
        cond[tag]=dict(r_first_second=r12, first_given_second=partial(r1,r2,r12), second_given_first=partial(r2,r1,r12),
                       joint_fit=project(v,z[:2],g))
    proj={str(k):project(v,y[:k],g) for k in range(1,len(y)+1)}
    cross=contrast_by_depth(v,others,m,tags,g)
    rec=dict(visible_depth=t+1, norm=mag(v,g)[0], cumulative_norm=mag(x[:t+1].sum(0),g)[0],
             to_other_increments_by_depth=cross, matched_reference_prefix_fits=proj,
             partial_other_first_and_second=cond,
             cumulative_to_other_cumulative_by_depth=contrast_by_depth(x[:t+1].sum(0),others,m,tags,g,True),
             to_other_cumulative_by_depth=contrast_by_depth(v,others,m,tags,g,True))
    if t:
        rv, w=first_residual(x,y,g,t)
        resid={}; coeff={}
        # Partners' residuals are assigned below with their *own* cross-hub instrument.
        rec.update(measured_fit_to_own_earlier=project(v,x[:t],g), shared_first_loading_relative_to_first=w,
                   instrumented_residual_norm_fraction=mag(rv,g)[0]/mag(v,g)[0],
                   own_prior_cumulative_cosine=cosine(v,x[:t].sum(0),g)[0,0],
                   old_cumulative_dot_fraction_of_energy_growth=2*v@g@x[:t].sum(0)/(v@g@v))
        if t>=2:
            a,b=cosine(v,x[:2],g)[0]; c=cosine(x[0],x[1],g)[0,0]
            rec['partial_own_first_and_second']=dict(first_given_second=partial(a,b,c), second_given_first=partial(b,a,c),
                                                     warning='same-chain incidences, not independent anchors')
    return rec


def add_residuals(rec, x, t, others, partners, m, tags, g):
    r,w=first_residual(x,others[m],g,t); controls={}
    for i,(y,tag) in enumerate(zip(others,tags)):
        if t >= len(y): continue
        ry, _=first_residual(y,partners[i],g,t)
        controls[tag]=cosine(r,ry,g)[0,0]
    rec['same_depth_residual_after_crosshub_first']=row_diag(controls,tags[m])
    if t<len(others[m]):
        y=others[m]; q=cosine(x[[0,t]],y[[0,t]],g)
        obs=q[1,1]; pred=q[1,0]*q[0,1]/q[0,0]
        rec['single_shared_axis_check']=dict(c11=q[0,0], c1t=q[0,1], ct1=q[1,0], ctt=obs,
                                             ctt_pred_rank1=pred, excess=obs-pred, det=q[0,0]*(obs-pred))


def verdict(step,t):
    compare=step['to_other_increments_by_depth']; early=compare[0]; same=compare[t] if t<len(compare) else None
    first_wins=early['rank_desc']==1 and early['matched']>0
    same_wins=same and same['rank_desc']==1 and same['null']['n']>0 and same['matched']>0
    if t==0:
        return dict(result='matched visible starting direction' if first_wins else 'ambiguous visible starting direction',
                    DOSE='Not a continuation test without an earlier source-specific reference.',NEW='Shared update does not imply a newly introduced listed cell.',
                    NULL='Weigh the matched first against its three mismatches; no listed teacher and repeatable training are compatible.')
    resid=step['same_depth_residual_after_crosshub_first']
    extra=resid['rank_desc']==1 and resid['null']['n']>0 and resid['matched']>0
    pattern=('first-axis alignment AND residual stage repeatability' if first_wins and extra else
             'residual stage repeatability, weak/non-specific first-axis alignment' if extra else
             'first-axis alignment; residual not separated or unavailable' if first_wins else
             'no separated matched first-axis or residual at this depth')
    return dict(result=pattern, first_beats_all_mismatches=first_wins,
                same_depth_beats_all_mismatches=bool(same_wins), residual_beats_all_available_mismatches=bool(extra),
                DOSE=('Some first-axis carryover; ' if first_wins else 'No positive rank-one first-axis win; ')+
                     ('fixed scalar-only continuation incomplete under independent hub noise.' if extra else 'a rotating/attenuated dose process cannot be excluded.'),
                NEW=('Replicated residual supports an additional update direction, not a new teacher.' if extra else
                     'No separated replicated residual, or missing comparison; hub-specific new data remains possible.'),
                NULL=('Unstructured branch-exchangeable drift disfavored descriptively; structured no-listed-teacher stage remains possible.'
                      if (first_wins or same_wins or extra) else 'No branch-specific direction established by these ranks; neither pure noise nor a no-teacher stage is proved.'))


def schedules(cumn, publics, path, strict, key_hub, alpha_ref):
    # These are deliberately scenarios, not estimates of the unobserved dose.
    named_anchor=next((p for p in path[1:] if p in publics),None)
    anchor=0 if strict else 1
    out={}
    for name,ds in candidate_schedules(strict).items():
        N=np.array(ds[:len(cumn)],float)
        if anchor>=len(N): continue
        ratios=cumn/cumn[anchor]; nr=N/N[anchor]
        preds={}
        for label,alpha in [('coherent_linear',1.),('diffusive_sqrt',.5),('conditional_keyed_geometry_fit',alpha_ref[name])]:
            if alpha is None: continue
            pred=nr**alpha
            preds[label]=dict(alpha=alpha, predicted_ratio=pred, log_observed_minus_predicted=np.log(ratios/pred))
        out[name]=dict(assumed_Mtok=N, reference_endpoint=path[anchor+1], observed_norm_ratio=ratios, models=preds)
    return dict(public_endpoint_on_path=named_anchor, keyed_chain=key_hub, identifiable_Mtok_per_edge=False,
                scenario_status='What-if only: zero target cell at hub; shared one-cell schedule across paths; constant coefficient per path.', scenarios=out)


def candidate_schedules(strict):
    # Strict starts at the first observed endpoint, with no assertion about its interior.
    if strict: return {'100_150_250':[100,150,250], '100_250_500':[100,250,500]}
    return {'50_100_150_250':[50,100,150,250], '50_100_250_500':[50,100,250,500], '25_100_150_250':[25,100,150,250]}


def interim(strict, manifest, base):
    grams=[]; names=[]; norm2=0.
    for f in sorted((ROOT/'prior').glob('mat12_*.npz')):
        with np.load(f) as z:
            keep=[i for i,id_ in enumerate(z['models']) if not strict or 'henryac/'+id_ in manifest]
            sel=[base,*z['models'][keep]]
            if grams: assert list(sel)==ids
            ids=list(sel)
            grams.append(np.pad(z['gram'][np.ix_(keep,keep)].astype(float),((1,0),(1,0))))
            norm2+=float(z['bnorm'])**2; names.append(f.stem[6:])
    assert len(names)==9
    G=np.stack(grams,axis=2); g=G.sum(2); d=np.sqrt(np.maximum(0,np.add.outer(g.diagonal(),g.diagonal())-2*g)); paths,*_=layout(d)
    eye=np.eye(len(ids)); groups=[[np.diff(eye[p],axis=0) for p in br] for br in paths]
    geo=dict(chains=[[[ids[j] for j in p] for p in br] for br in paths], match=best_match(*groups,g))
    return ids, names, G, norm2, geo


def run(args, strict):
    manifest=json.loads((ROOT/'data/challenge.json').read_text())['students']
    fam=json.loads((ROOT/'data/families.json').read_text())['G12']; base=fam['control']
    public={k:v for k,v in fam['public_keys_Mtok'].items() if k!=base}; tag='_strict' if strict else ''
    if args.prior9:
        ids,names,G,norm2,geo=interim(strict,manifest,base)
    else:
        geo=json.loads((args.geometry_strict if strict else args.geometry).read_text())
        assert geo['tier']==('strict' if strict else 'full')
        with np.load(args.gram) as z:
            keep=[i for i,r in enumerate(z['ids']) if not strict or 'henryac/'+r in manifest]; ids=z['ids'][keep].tolist()
            G=z['gram'][keep][:,keep]; names=z['names'].tolist(); norm2=np.square(z['norms'][ids.index(base)]).sum()
        assert set(ids)==set(geo['ids']) and ids[0]==base
    paths=geo['chains']; match=list(geo['match']); match_inv=np.argsort(match).tolist(); g=G.sum(2)
    assert sorted(match)==list(range(4)) and all(len(b)==4 for b in paths)
    assert {r for br in paths for p in br for r in p} == set(ids)-{base}
    if strict: assert all('henryac/'+r in manifest for r in ids)
    eye=np.eye(len(ids)); groups=[[np.diff(eye[[ids.index(id_) for id_ in p]],axis=0) for p in br] for br in paths]
    assert list(best_match(*groups,g))==match
    layers=np.array([int(m.group(1)) if (m:=re.search(r'layers[._](\d+)[._]',name)) else -1 for name in names]); keypaths=[(p,x) for br,grp in zip(paths,groups) for p,x in zip(br,grp) if set(p)&public.keys()]
    assert len(keypaths)==2
    common=set.intersection(*[{(cap,teacher) for cap,teachers in key.items() for teacher,v in teachers.items() if v>0} for key in public.values()]); cap,teacher=next(iter(common)); assert len(common)==1
    doses={p:key[cap][teacher] for p,key in public.items()}; anchor=0 if strict else 1
    assert all(p[anchor+1] in public for p,x in keypaths)
    alpha_ref={s:(None if strict else np.mean([np.log(mag(x[0]+x[1],g)[0]/mag(x[0],g)[0])/np.log(ds[1]/ds[0]) for _,x in keypaths])) for s,ds in candidate_schedules(strict).items()}
    keymatch=any(p[anchor+1] in public and paths[1][match[i]][anchor+1] in public for i,p in enumerate(paths[0]))
    out=dict(tier='strict' if strict else 'full', source='9 prior physical matrix Grams; separate MST and first matching per tier' if args.prior9 else str(args.gram.name)+' and '+(args.geometry_strict if strict else args.geometry).name,
             matrix_count=len(names), n_checkpoints=len(ids), path_order='All depths count only links observed in this tier; interior of a link is not observed.',
             metric='Unweighted sum of physical tensor Grams; cosine after summation. Norms in raw Frobenius units.',
             null='All differently matched paths at the other hub at the same reference depth; includes related/near-miss branches. No common endpoints across hubs. Later depths have fewer partners. Ranks descriptive; four pairs, not eight independent trials.',
             inference_limits='DOSE=further data from the same listed source, NEW=different listed source, NULL=no listed source. Rank-one test targets a stationary shared direction plus independent hub noise, not every DOSE model. NULL can have reproducible branch-conditioned or generic optimizer/curriculum directions. Empirical mismatch null is not a labeled zero-teacher stage. Joint projection residual includes stochastic updates, rounding and missing directions.',
             projection='Fit target increment against first k measured opposite-hub increments using unconstrained least squares; coefficient order=visible depth order. Partial cosines residualize BOTH vectors on the conditioning reference. Own-hub fits may have shared-endpoint bias.',
             residual_test='For each hub and depth t>1, beta=<tA,1B>/<1A,1B>; rA=tA-beta*1A (symmetric definition for B). Under a single cross-hub-shared axis, <rA,rB>=0. Compare with residuals of independently instrumented mismatched branches. Full-sample tetrad uses cos units; first/second can be correlated. Held-out blocks freeze both betas and matching on the opposite layer half. Cross-hub noise independence and a nonzero matching denominator are assumptions.',
             keys=dict(endpoint_keys_Mtok=public, common_positive_cell=[cap,teacher], endpoint_dose_Mtok=doses, keyed_paths_matched=keymatch, visible_key_depth=anchor+1,
                       identified='Endpoint totals only. No keyed hub or keyed adjacent same-source pair: no token split, per-link power exponent, or norm-to-Mtok calibration identified.',
                       conditional='Under additive nonnegative accounting, an identical positive cell on both keyed paths must lie in their intersection. Two different positive cells common to both paths cannot fit. Their shared-cell path increment is in [0,100] Mtok in each hub; exactly 100 only if absent at its hub. This does not apply to distinct hub-specific branches without additional assumptions.',
                       scenario_alpha=alpha_ref, alpha_estimation='In full: fit average keyed log cumulative norm ratio at visible depths 1,2 under each hypothetical dosage ratio. No independent token contrast; later endpoints are predictions, not keyed validation. In strict: no exponent fit; never impute unobserved steps.'),
             assignment_note='All-stage same-availability permutations among complete matched pairs (first-edge match selected). fraction_ge is an empirical assignment rank, not a sampling p-value. Folds are disjoint tensor layers, not independent checkpoints; paths fixed. Small sets or singleton depths cannot resolve a null.',chains=[], stage_assignment={'all':permutation_panel(groups,g,g)},tensor_split={})
    for side,part in [('lower', (layers>=0)&(layers<24)),('upper',layers>=24)]:
        train=(layers>=0)&~part; out['tensor_split'][side]=dict(test_n=int(part.sum()),train_n=int(train.sum()),test_layers='0:23' if side=='lower' else '24:47', **permutation_panel(groups,G[:,:,part].sum(2),G[:,:,train].sum(2)))
    for h in range(2):
        others=groups[1-h]; tags=[p[1] for p in paths[1-h]]; partners=[groups[h][i] for i in (match_inv if h==0 else match)]
        for i,(p,x) in enumerate(zip(paths[h],groups[h])):
            m=(match if h==0 else match_inv)[i]; y=others[m]; cn=mag(x.cumsum(0),g); n=mag(x,g)
            rep=dict(path=p, partner_path=paths[1-h][m], own_increment_cosines=cosine(x,x,g),
                     matched_increment_cosines=cosine(x,y,g), matched_cumulative_cosines=cosine(x.cumsum(0),y.cumsum(0),g),
                     matched_cumulative_to_increment_cosines=cosine(x.cumsum(0),y,g),
                     growth=dict(increment_norm=n, cumulative_norm=cn, increment_to_first_ratio=n/n[0], cumulative_to_first_ratio=cn/cn[0],
                                 cumulative_over_quadrature=cn/np.sqrt(np.cumsum(n**2)), cumulative_over_aligned_upper=cn/n.cumsum(),
                                 cumulative_over_base_norm=cn/np.sqrt(norm2)), stages=[])
            for t in range(len(x)):
                d=depth_report(x,t,others,m,tags,g)
                if t: add_residuals(d,x,t,others,partners,m,tags,g)
                d['verdict']=verdict(d,t); rep['stages'].append(d)
            rep['verdict']='; '.join(f"visible {j+1}: {d['verdict']['result']}" for j,d in enumerate(rep['stages']))+'. Teacher-status unresolved.'
            rep['dose_sensitivity']=schedules(cn,public,p,strict,bool(set(p)&public.keys()),alpha_ref)
            out['chains'].append(rep)
    outpath=args.out / ('chain'+('_prior9' if args.prior9 else '')+tag+'.json')
    def convert(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        raise TypeError(type(x))
    outpath.write_text(json.dumps(out,default=convert,indent=1,allow_nan=False)+'\n'); print(outpath)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior9', action='store_true'); parser.add_argument('--tier',choices=['strict','full','both'],default='both')
    parser.add_argument('--gram', type=Path, default=OUT/'g12_gram.npz'); parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--geometry',type=Path,default=OUT/'geometry.json'); parser.add_argument('--geometry-strict',type=Path,default=OUT/'geometry_strict.json')
    args=parser.parse_args()
    for strict in ([True,False] if args.tier=='both' else [args.tier=='strict']): run(args,strict)
