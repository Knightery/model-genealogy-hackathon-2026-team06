#!/usr/bin/env python3
"""CPU-only, one endpoint. OPENBLAS_NUM_THREADS=1 .venv/bin/python agents/ThinkWeight/wpower_score.py results/ThinkWeight/power_5ea7dc.npz
"""
import argparse
import re
from pathlib import Path

import numpy as np
from wdir_score import ATOL, CAPS, TEACHERS, digest, dump, group_stats, labels

SHAPE=(2,4,13,3,12,32,2)
SEED=49973


def get(z,key,shape,nonnegative=True):
    a=z[key]
    if a.shape!=shape or a.dtype.kind not in 'ifu' or not np.isfinite(a).all() or (nonnegative and np.any(a<0)):
        raise ValueError(f'invalid {key}: expected finite {shape}')
    return a.astype(float)


def p_ge(draws,obs,exact):
    # MC +1; exact enumeration already includes identity. Relative tolerance protects exact ties at any dot scale.
    tol=64*np.finfo(float).eps*max(float(np.max(np.abs(draws))),abs(obs))
    return (int(np.count_nonzero(draws>=obs-tol))+int(not exact))/(len(draws)+int(not exact))


def randomized(table,d,n,r,origins,caps,sources,signs,mode):
    """d and n: [origin,cap,source,block]; r: residual energy by block."""
    b=len(r); exact=mode=='layer'; outside=[i for i,s in enumerate(sources) if s not in TEACHERS]
    listed=[i for i,s in enumerate(sources) if s in TEACHERS]
    total=d.sum(axis=-1); den=np.sqrt(n.sum(axis=-1)*r.sum()); cos=total/den
    dd=(signs@d.reshape(-1,b).T).reshape(-1,*total.shape); cc=dd/den
    cm=cc-cc[:,:,:,outside].max(axis=3,keepdims=True)
    maxima={k:v.reshape(len(dd),-1).max(axis=1) for k,v in [('cos',cc),('abs_cos',np.abs(cc)),('dot',dd),('margin',cm[:,:,:,listed])]}
    left_den=np.sqrt(np.maximum(0,(n.sum(axis=-1,keepdims=True)-n)*(r.sum()-r)))
    if (left_den<=0).any(): raise ValueError('delete-one block leaves undefined cosine')
    left_dot=total[...,None]-d; left_cos=left_dot/left_den
    left_margin=left_cos-left_cos[:,:,outside,:].max(axis=2,keepdims=True)
    def span(v): return [float(v.min()),float(v.max())]
    for oi,o in enumerate(origins):
        for ci,c in enumerate(caps):
            for si,s in enumerate(sources):
                ix=(oi,ci,si); rec=table[o][s+'|'+c]; lc=left_cos[ix]
                rank=np.sum(left_cos[oi,ci]>=lc-ATOL,axis=0)
                rec[mode]={'null_dot_sd':float(dd[(slice(None),)+ix].std(ddof=int(not exact))),
                           'null_cos_sd':float(cc[(slice(None),)+ix].std(ddof=int(not exact))),
                           'p_one_sided_cos':p_ge(cc[(slice(None),)+ix],cos[ix],exact),
                           'p_maxT_dot_positive':p_ge(maxima['dot'],total[ix],exact),
                           'p_maxT_cos_positive':p_ge(maxima['cos'],cos[ix],exact),
                           'p_maxT_abs_cos':p_ge(maxima['abs_cos'],abs(cos[ix]),exact),
                           'p_maxT_listed_minus_best5':p_ge(maxima['margin'],rec['margin_over_five_outside'],exact) if si in listed else None,
                           'delete_one_dot_range':span(left_dot[ix]),'delete_one_cos_range':span(lc),
                           'delete_one_rank13_range':[int(rank.min()),int(rank.max())],
                           'delete_one_margin_range':span(left_margin[ix]),
                           'delete_one_cos_jackknife_se':float(np.sqrt((b-1)/b*np.sum((lc-lc.mean())**2)))}


def analyze(path):
    m=re.fullmatch(r'power_(5ea7dc|397bf0)\.npz',path.name)
    if not m: raise ValueError('power test is restricted to the two public endpoint files')
    with np.load(path,allow_pickle=False) as z:
        sources,caps=labels(z['sources'],13),labels(z['caps'],4)
        dirs,origins=labels(z['directions'],3),labels(z['origins'],2)
        if not set(TEACHERS)<=set(sources) or set(caps)!=set(CAPS) or set(dirs)!={'raw','adam','sign'} or set(origins)!={'student','restored'}:
            raise ValueError('invalid candidate or gradient panel')
        if not np.array_equal(z['layers'],np.arange(12,24)) or set(labels(z['proj_names'],2))!={'down_proj','gate_up_proj'}:
            raise ValueError('expected full upper 12 layers and both projections')
        shape=SHAPE[-3:]; coords=get(z,'coord_count',shape); words=int(coords.sum())
        if words!=9555148800 or np.any(coords<=0): raise ValueError(f'incomplete power coverage: {words}')
        res=get(z,'residual_sq',shape); rn=get(z,'r_nonzero',shape)
        dn=get(z,'dir_sq',SHAPE); dot=get(z,'dot',SHAPE,False); gn=get(z,'grad_nonzero',SHAPE[:3]+shape)
        if np.any(rn>coords) or np.any(gn>coords) or np.any(np.abs(dot)>np.sqrt(res*dn)*(1+5e-5)):
            raise ValueError('inconsistent block moments or coverage')
        loss=get(z,'loss',SHAPE[:3]); tokens=get(z,'target_tokens',(4,13)); ids=z['prompt_ids'].astype(str)
        if ids.shape!=(4,4) or any(len(set(row))!=4 or not all(row) for row in ids) or np.any(tokens<=0) or np.any(np.ptp(tokens,axis=1)!=0):
            raise ValueError('unmatched four-prompt panel')
        out={'student':m[1],'sources':sources,'caps':caps,'origins':origins,'primary':'sign','words':words,'residual_sq':float(res.sum()),
             'r_nonzero':int(rn.sum()),'grad_nonzero':gn.sum(axis=(-3,-2,-1)).astype(np.int64).tolist(),
             'iid_isotropic_cos_sd_benchmark':1/np.sqrt(words),'prompt_ids':ids.tolist(),'target_tokens':tokens.astype(int).tolist(),
             'expert_seed':SEED,'scores':{}}
        li=list(z['layers']).index(20); pi=labels(z['proj_names'],2).index('down_proj')
        small_count=int(get(z,'mask_count',())); small_r=float(get(z,'mask_residual_sq',()))
        small_dot=get(z,'mask_dot',SHAPE[:4],False); small_n=get(z,'mask_dir_sq',SHAPE[:4])
        full_r=float(res[li,:,pi].sum()); full_dot=dot[...,li,:,pi].sum(axis=-1); full_n=dn[...,li,:,pi].sum(axis=-1)
        if small_count!=184320 or not (0<small_r<=full_r*(1+5e-5)) or np.any(small_n<=0) or np.any(small_n>full_n*(1+5e-5)):
            raise ValueError('inconsistent nested layer20 down projection moments')
        small_c=small_dot/np.sqrt(small_r*small_n); full_c=full_dot/np.sqrt(full_r*full_n)
        out['paired_coverage']={'mask_words':small_count,'full_layer20_down_words':int(coords[li,:,pi].sum()),
            'mask_residual_sq':small_r,'full_layer20_down_residual_sq':full_r,
            'interpretation':'Same gradient, prompts, origin, layer and projection. The mask is a subset of the full tensor, not a second independent draw. Neither subset differences nor their ranks have an IID standard error here.'}
    # Both projections and all coordinates of a block receive the SAME sign. All grad directions and cells share signs.
    layer=1.-2*((np.arange(4096)[:,None]>>np.arange(12))&1)
    expert=np.random.default_rng(SEED).choice([-1.,1.],size=(9999,32))
    for j,meth in enumerate(dirs):
        d=dot[:,:,:,j]; n=dn[:,:,:,j]; total=d.sum(axis=(-3,-2,-1)); ns=n.sum(axis=(-3,-2,-1))
        if np.any(ns<=0) or res.sum()<=0: raise ValueError('undefined full-panel cosine')
        cos=total/np.sqrt(res.sum()*ns)
        table={o:{} for o in origins}
        for oi,o in enumerate(origins):
            for ci,c in enumerate(caps):
                g=group_stats(cos[oi,ci],sources)
                masked=group_stats(small_c[oi,ci,:,j],sources); same_layer=group_stats(full_c[oi,ci,:,j],sources)
                for si,s in enumerate(sources):
                    ix=(oi,ci,si); v=float(cos[ix]); margin=v-g['outside_max']
                    table[o][s+'|'+c]={'dot':float(total[ix]),'dir_sq':float(ns[ix]),'cos':v,
                        'rank13':g['rank13'][s],'rank8':g['rank8'].get(s),'outside_max':g['outside_max'],'outside_argmax':g['outside_argmax'],
                        'margin_over_five_outside':margin,'above_five_outside':margin>ATOL,'loss':float(loss[ix])}
                    sx=(*ix,j); mc=float(small_c[sx]); fc=float(full_c[sx])
                    table[o][s+'|'+c]['paired_layer20_down']={
                        'mask_dot':float(small_dot[sx]),'mask_dir_sq':float(small_n[sx]),'mask_cos':mc,'mask_rank13':masked['rank13'][s],
                        'mask_outside_max':masked['outside_max'],'full_dot':float(full_dot[sx]),'full_dir_sq':float(full_n[sx]),
                        'full_cos':fc,'full_rank13':same_layer['rank13'][s],'full_outside_max':same_layer['outside_max'],
                        'full_minus_mask_cos':fc-mc}
        for mode,axes,signs in [('layer',(-2,-1),layer),('expert',(-3,-1),expert)]:
            randomized(table,d.sum(axis=axes),n.sum(axis=axes),res.sum(axis=axes),origins,caps,sources,signs,mode)
        out['scores'][meth]=table
    out['method']='R = student minus own decoded copy on all included coordinates. No sign inversion of stored descent statistics. Sum dots and squared norms BEFORE taking cosine; positive means alignment. sign=-sign(g) primary; Adam epsilon and raw descent descriptive. For each block scheme, reflect residual sign wholesale for each of 12 layers (all 4096 patterns) or each of 32 expert indices across all layers (9999 random patterns; +1 p), shared across both roles, origins, caps, sources, methods. Conditional null requires invariance under these sign flips; independence is not established by word count. MaxT raw cosine/dot across 2 origins x 4 caps x 13 sources within method; matched margin uses best outside separately per draw/cap/origin, maximum across 64 listed tests. Negative extrema are two-sided diagnostics, not positive descent evidence. Clustered SD describes randomized orientations, not sampling over prompts; delete-one recomputes cosine norms and all ranks. 1/sqrt(words) only an isotropic IID benchmark. Same prompts/residual at both origins, no independent prompt replication.'
    out['input_sha256']=digest(path)
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('input',type=Path); a=ap.parse_args()
    out=analyze(a.input); dest=a.input.with_name(f"wpower_{out['student']}.json"); dump(dest,out); print(dest)


if __name__=='__main__':main()
