"""CPU-only paired public O21 rollback analysis. No model loading, corpus, training or network access.

From the study root, once both LP files for an endpoint exist:
  OPENBLAS_NUM_THREADS=1 .venv/bin/python agents/ThinkWeight/rollback_gain.py --student 5ea7dc
  OPENBLAS_NUM_THREADS=1 .venv/bin/python agents/ThinkWeight/rollback_gain.py --student 397bf0
"""
import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/ThinkWeight'
PUBLIC = ('5ea7dc', '397bf0')
CAPS = ('reasoning', 'math', 'IF', 'agentic')
TEACHERS = ('large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron')
SEED = 5519


def load(path):
    """Validate the actual writer's four-decimal span and per-token log probabilities."""
    records, qc = {}, Counter()
    with gzip.open(path, 'rt') as f:
        for lineno, line in enumerate(f, 1):
            r = json.loads(line)
            try:
                tag,t,p = r['text_id'].split(':'); c = p.split('-',1)[0]; v = r['variant']
                if tag!='T' or t not in TEACHERS or c not in CAPS or v not in ('flat','rc','c'):
                    raise ValueError('not an allowed candidate teacher record')
                key = (v,c,p,t)
                if key in records:
                    raise ValueError('duplicate (text_id,variant)')
                spans = [r[k] for k in ('n_prefix','n_a','n_b')]
                if v=='rc' and ('n_open' in r or 'n_close' in r):
                    spans += [r['n_open'],r['n_close']]
                if any(type(n) is not int or n < 0 for n in spans):
                    raise ValueError('invalid token count')
                pre,na,nb = spans[:3]; n=na+nb
                if pre<1 or not 1<=n<=512 or (v!='rc' and na!=0) or (v=='rc' and sum(spans[3:])>na):
                    raise ValueError('invalid span boundaries')
                lp = r['tok_lp']
                if not isinstance(lp,list) or len(lp)!=n:
                    raise ValueError('tok_lp length differs from n_a+n_b')
                x = np.asarray(lp)
                if x.dtype.kind not in 'fiu' or not np.isfinite(x).all() or np.any(x>0):
                    raise ValueError('non-finite or positive token log probability')
                a,b = r['lp_a'],r['lp_b']
                for xs,val in ((x[:na],a),(x[na:],b)):
                    if not math.isfinite(val) or val>0 or abs(xs.sum()-val) > (len(xs)+1)*.000050001:
                        raise ValueError('invalid span logp or mismatch beyond decimal rounding')
                    if not len(xs) and val!=0:
                        raise ValueError('nonzero empty-span total')
                records[key] = (tuple(spans), a+b)
                qc[v+'_records']+=1; qc['target_tokens']+=n
                qc['tok_lp_equal_zero']+=int((x==0).sum())
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f'{path.name}:{lineno} ({r.get("text_id")}, {r.get("variant")}): {e}') from e
    if not records:
        raise ValueError(f'empty file: {path}')
    return records, {**qc,'tok_lp_positive':0, 'tok_lp_nonnegative':qc['tok_lp_equal_zero']}


def match(student, restored, allow_subset):
    extra = restored.keys()-student.keys()
    if extra:
        raise ValueError(f'{len(extra)} unmatched rollback keys, e.g. {min(extra)}')
    missing = student.keys()-restored.keys()
    # Content-only (c) is not a requested evaluation variant. A rollback file may omit it entirely.
    required_missing = [k for k in missing if k[0] in ('flat','rc')]
    if required_missing and not allow_subset:
        raise ValueError(f'{len(required_missing)} missing flat/rc rollback keys, e.g. {min(required_missing)}; '
                         'use --allow-subset ONLY for an intentionally restricted design')
    pairs = {}
    for k,(shape,rb) in restored.items():
        sshape,slp = student[k]
        if sshape[:3]!=shape[:3] or (len(sshape)==len(shape)==5 and sshape!=shape):
            raise ValueError(f'prefix or target/markup span mismatch: {k}: {sshape} != {shape}')
        pairs[k] = (slp-rb, shape[1]+shape[2])
    return pairs, {'missing_rollback_by_variant':dict(Counter(k[0] for k in missing)),
                   'missing_requested_keys':['|'.join(k) for k in sorted(required_missing)],
                   'paired_by_variant':dict(Counter(k[0] for k in pairs)),
                   'same_target_identity':'Matched text_id/variant and span lengths; these files do not contain token IDs. Equal lengths alone do not prove token identity.'}


def ratio(diff, count):
    return np.divide(diff, count, out=np.full(count.shape, np.nan), where=count!=0)


def dc(s, cols):
    """Center only on a rectangular support (all four capabilities; no NA-to-zero imputation)."""
    out=np.full(s.shape,np.nan)
    if cols.any():
        x=s[...,cols]
        out[...,cols]=x-x.mean(-1,keepdims=True)-x.mean(-2,keepdims=True)+x.mean((-2,-1),keepdims=True)
    return out


def analyze(pairs, view, draws):
    # The sensitivity deliberately uses the same observed reply IDs as rc, not just six teacher names.
    v='flat' if view=='flat_rc_matched' else view
    cells={(c,p,t): val for (z,c,p,t),val in pairs.items() if z==v and
           (view!='flat_rc_matched' or ('rc',c,p,t) in pairs)}
    shape=(len(CAPS),len(TEACHERS)); totals=np.zeros((*shape,2)); docs=np.zeros(shape,dtype=int)
    boot=np.full((draws,*shape),np.nan); null=np.full_like(boot,np.nan)
    blocks={}; rng=np.random.default_rng(SEED); shuf=np.random.default_rng(SEED+1)
    for ci,c in enumerate(CAPS):
        pids=sorted({p for cap,p,_ in cells if cap==c}); blocks[c]=pids
        if not pids: continue
        # Missing replies contribute zero *tokens*, not an observed gain of zero.
        a=np.array([[cells.get((c,p,t),(0.,0)) for t in TEACHERS] for p in pids])
        totals[ci]=a.sum(0); docs[ci]=(a[:,:,1]>0).sum(0)
        # Resample a whole matched prompt vector; do not resample individual tokens/teachers.
        n=len(pids); wt=rng.multinomial(n,np.full(n,1/n),size=draws)
        boot[:,ci]=ratio(wt@a[:,:,0],wt@a[:,:,1])
        # Conditional randomization: permute complete (diff,tokens) records among PRESENT
        # teachers within each cap/prompt. Preserve missingness; recompute cell ratios and centering.
        sums=np.zeros((draws,len(TEACHERS),2))
        for row in a:
            present=np.flatnonzero(row[:,1]>0)
            order=shuf.random((draws,len(present))).argsort(axis=1)
            sums[:,present,:]+=row[present][order]
        null[:,ci]=ratio(sums[:,:,0],sums[:,:,1])
    raw=ratio(totals[:,:,0],totals[:,:,1]); cols=np.isfinite(raw).all(0)
    return dict(raw=raw, centered=dc(raw,cols), raw_boot=boot, centered_boot=dc(boot,cols),
                raw_null=null, centered_null=dc(null,cols), gain_sum=totals[:,:,0],
                tok=totals[:,:,1].astype(int), docs=docs, cols=cols, blocks=blocks)


def num(v):
    return None if not np.isfinite(v) else float(v)


def grid(a):
    return {c:{t:num(a[i,j]) for j,t in enumerate(TEACHERS)} for i,c in enumerate(CAPS)}


def summarize(a):
    out={'prompt_ids':a['blocks'],'supported_in_all_caps':[t for t,b in zip(TEACHERS,a['cols']) if b],
         'matched_replies':grid(a['docs']),'target_tokens':grid(a['tok']),
         'sum_logp_difference':grid(np.where(a['docs']>0,a['gain_sum'],np.nan))}
    for k in ('raw','centered'):
        s=a[k]; b=a[k+'_boot']
        lo=np.full(s.shape,np.nan); hi=lo.copy()
        for i,j in zip(*np.where(np.isfinite(s))):
            y=b[:,i,j]; valid=y[np.isfinite(y)]
            if len(valid): lo[i,j],hi[i,j]=np.quantile(valid,[.025,.975])
        out[k]={'gain':grid(s),'q025_boot':grid(lo),'q975_boot':grid(hi),
                'within_cap_rank':grid(rankdata(-s,axis=-1,nan_policy='omit'))}
    return out


def evaluation(a,truth):
    """Keys annotate already-computed matrices; they never choose variants, signs or nulls."""
    pos=np.argwhere(truth); ev={}
    def interval(arr):
        valid=arr[np.isfinite(arr)]
        return [float(x) for x in np.quantile(valid,[.025,.975])] if len(valid) else None
    for k in ('raw','centered'):
        s=a[k]; b=a[k+'_boot']; u=a[k+'_null']
        r,br,ur=(rankdata(-x,axis=-1,nan_policy='omit') for x in (s,b,u))
        global_r=rankdata(-s.ravel(),nan_policy='omit').reshape(s.shape)
        keyed={}; ix=[(i,j) for i,j in pos if np.isfinite(s[i,j])]
        for i,j in pos:
            rec=None
            if (i,j) in ix:
                comp=ur[:,i,j]; comp=comp[np.isfinite(comp)]
                boot=br[:,i,j]; ok=boot[np.isfinite(boot)]
                rec={'gain':float(s[i,j]),'within_cap_rank':float(r[i,j]),'out_of':int(np.isfinite(s[i]).sum()),
                     'all_cell_rank':float(global_r[i,j]),'boot_rank_interval':interval(boot),
                     'boot_unique_top1_frequency':float((ok==1).mean()) if len(ok) else None,
                     'null_rank_interval':interval(comp),'null_p_rank_le':(1+int((comp<=r[i,j]).sum()))/(len(comp)+1)}
            keyed[f'{CAPS[i]}/{TEACHERS[j]}']=rec
        stats={'keyed':keyed,'keyed_cells':len(pos),'available':len(ix),'top1_hits':None,
               'all_cell_top3_hits':None,'null_p_ge_hits':None,'null_hits_histogram':{},'bootstrap_hits_histogram':{}}
        if ix:
            ci,tj=zip(*ix); hits=int((r[ci,tj]==1).sum()); stats['top1_hits']=hits
            stats['all_cell_top3_hits']=int((global_r[ci,tj]<=3).sum())
            for label,rr in [('null',ur),('bootstrap',br)]:
                subset=rr[:,ci,tj]; valid=subset[np.isfinite(subset).all(axis=1)]
                counts=(valid==1).sum(1)
                stats[label+'_hits_histogram']={str(h):int((counts==h).sum()) for h in range(len(ix)+1)}
                if label=='null' and len(counts): stats['null_p_ge_hits']=(1+int((counts>=hits).sum()))/(len(counts)+1)
        ev[k]=stats
    return ev


def markdown(result):
    def fmt(x): return 'NA' if x is None else f'{x:+.6f}'
    print(f"## Public O21 {result['student']}: student minus restored (nats/target token)")
    for name,view in result['views'].items():
        cols=TEACHERS if name=='flat' else view['supported_in_all_caps']
        print(f'\n### {name}'+(' (primary)' if name=='flat' else ' (sensitivity)'))
        skipped=[t for t in TEACHERS if t not in cols]
        if skipped: print('Outside complete four-capability support (NA): '+', '.join(skipped))
        if not cols: continue
        for k in ('raw','centered'):
            print(f'\n{k}\n\n| capability | '+' | '.join(cols)+' |\n|---|'+'---:|'*len(cols))
            for c in CAPS: print('| '+c+' | '+' | '.join(fmt(view[k]['gain'][c][t]) for t in cols)+' |')
            e=view['key_evaluation'][k]; h=e['top1_hits']; n=e['available']
            print(f"\nUnique top-1 in keyed capability: {h}/{n}; all-cell top-3: {e['all_cell_top3_hits']}/{n}; null P(hits≥observed): {e['null_p_ge_hits']}; public keyed cells: {e['keyed_cells']}.")
            print('\n| keyed cell | within-cap rank | bootstrap rank 95% | null rank 95% |\n|---|---:|---|---|')
            for cell,r in e['keyed'].items():
                row='NA | NA | NA' if r is None else f"{r['within_cap_rank']:g}/{r['out_of']} | {r['boot_rank_interval']} | {r['null_rank_interval']}"
                print(f'| {cell} | {row} |')
    print('\nTies use midranks; top-1 requires a unique winner. No inference about absence from the no-positive capability.')


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--student',required=True,choices=PUBLIC)
    ap.add_argument('--draws',type=int,default=1999,help='replicates for each prompt-block bootstrap and permutation null')
    ap.add_argument('--allow-subset',action='store_true',help='explicitly permit missing requested rollback keys; record all omitted IDs')
    args=ap.parse_args(); sid=args.student
    if args.draws<1: ap.error('--draws must be positive')
    p=ROOT/f'results/FwdGain/lp_{sid}.jsonl.gz'; q=OUT/f'lp_rollback_{sid}.jsonl.gz'
    for path in (p,q):
        if not path.is_file(): ap.exit(1,f'Pending input: {path}\n')
    student,sqc=load(p); restored,rqc=load(q)
    pairs,mqc=match(student,restored,args.allow_subset)
    if not any(k[0]=='flat' for k in pairs): raise ValueError('no primary flat pairs')
    views={v:analyze(pairs,v,args.draws) for v in ('flat','rc','flat_rc_matched')}
    # Public key opened after every score and all resamples are fixed.
    keyfile,=(ROOT/'data/keys').glob(f'{sid}*.json')
    key=json.loads(keyfile.read_text())['ground_truth']; truth=np.array([[bool(key[c][t]) for t in TEACHERS] for c in CAPS])
    result={'student':sid,'inputs':[str(f.relative_to(ROOT)) for f in (p,q)],'public_key_evaluation_only':keyfile.name,
            'quality':{'student':sqc,'restored':rqc,'pairing':mqc,'allow_subset':args.allow_subset},
            'method':{'primary':'flat, all eight teachers; sum over replies of (student lp_a+lp_b minus restored lp_a+lp_b) divided by total target tokens. Prefix excluded.',
                      'secondary':'rc uses native channel with scored markup; flat_rc_matched uses the same reply IDs, not necessarily identical target tokens. Missing entries are null, never zero-filled gains.',
                      'centered':'Raw cell minus unweighted cap mean minus teacher mean plus grand mean over rectangular all-four-cap support.',
                      'uncertainty':'Resample whole prompt IDs within each cap, preserving all their teacher records. Randomization independently shuffles paired (LP difference, target length) records among observed teachers per cap/prompt, retaining missingness. Recompute ratios and centering in each draw. Descriptive conditional exchangeability null, not a causal teacher-identification test.',
                      'limits':'Paired restoration contrast is not a base-parent delta. Absolute gains can reflect batch/precision, channel, prompt distribution or general quality; CIs describe prompt variability, not restoration or model uncertainty. Shared keys are not independent replications.',
                      'logp_check':'Finite token and span logp <=0 required. Rounded zero (-0.0 included) is legal; positive logp means probability >1 and is rejected. Check span sums against per-token values with four-decimal rounding allowance.',
                      'seed':SEED,'draws':args.draws},
            'views':{v:{**summarize(a),'key_evaluation':evaluation(a,truth)} for v,a in views.items()}}
    path=OUT/f'rollback_gain_{sid}.json'; tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n'); tmp.replace(path)
    markdown(result); print(f'\nJSON: {path}')


if __name__=='__main__':
    main()
