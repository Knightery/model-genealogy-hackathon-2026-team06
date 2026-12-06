"""Key-conditioned exact block factors; fully adapted SMC for the remaining complete graph.
Single-thread CPU: OPENBLAS_NUM_THREADS=1 .venv/bin/python agents/TheoryDecode/decoder.py
"""
import argparse, itertools, json, math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.special import logsumexp,softmax
from geometry import OUT, ROOT, CAP, TEA, MAN, S, angular_model, load_geometry, source_kernel

D = (50,100,250)
A = S+len(CAP)

@dataclass
class Block:
    edges: list                # internal tree edge indices
    mix: np.ndarray            # state x edges x (listed and nuisance sources); singleton scale immaterial
    doses: np.ndarray          # state x edges x listed sources (-1: dose analytically integrated)
    lp: np.ndarray             # log prior conditioned on local hard key


def blocks_for(d, anonymous=.25):
    blocks=[]; covered=set(); hard_counts=[]; owner={}
    p0=.40-anonymous; assert 0<p0 and anonymous>0
    single=[(-1,0,p0)]+[(s,0,anonymous/len(CAP)) for s in range(S,A)]
    for name,key in d['keys'].items():
        es=d['paths'][name]; assert not covered.intersection(es) and len(es) in (2,3)
        opts=single+[(s,n,.60/S/len(D)) for s in np.flatnonzero(key) for n in D if n<=key[s]]
        dose=[]; v=[]; logp=[]; hard=set()
        for comb in itertools.product(opts,repeat=len(es)-1):
            x=np.zeros((len(es),S),np.int16); m=np.zeros((len(es),A)); lp=0.
            for j,(s,n,p) in enumerate(comb,1):
                if s>=0: m[j,s]=1
                if 0<=s<S: x[j,s]=n
                lp+=np.log(p)
            x[0]=key-x.sum(axis=0)
            if np.any(x[0]<0): continue
            # Hub cell mass: Bernoulli(.15) then uniform 50,100,150,200,250. Zero elsewhere.
            k=np.count_nonzero(x[0]); lp+=k*np.log(.15/5)+(S-k)*np.log(.85)
            m[0,:S]=x[0]; hard.add(x.tobytes()); v.append(m); dose.append(x); logp.append(lp)
        lp=np.array(logp); block=Block(es,np.array(v),np.array(dose),lp-logsumexp(lp)); blocks.append(block); covered.update(es); hard_counts.append(len(hard))
    for e in range(len(d['edges'])):
        if e in covered: continue
        opts=single+[(s,-1,.60/S) for s in range(S)]
        m=np.zeros((len(opts),1,A)); x=np.zeros((len(opts),1,S),dtype=np.int16)
        for i,(s,n,_) in enumerate(opts):
            if s>=0: m[i,0,s]=1
            if 0<=s<S: x[i,0,s]=n
        blocks.append(Block([e],m,x,np.log([p for _,_,p in opts])))
    for i,b in enumerate(blocks):
        for e in b.edges: owner[e]=i
    groups=[(0,1)]
    for a,b in d['matched']:
        pair=(owner[a],owner[b]);
        if min(pair)<2: assert set(pair)=={0,1}; continue
        groups.append(pair)
    used={j for g in groups for j in g}; groups.extend((i,) for i in range(len(blocks)) if i not in used)
    assert sorted(j for g in groups for j in g)==list(range(len(blocks)))
    hard=math.prod(hard_counts)*(1+S*len(D))**(len(blocks)-2)
    return blocks,groups,dict(by_key=hard_counts,n_free=len(blocks)-2,total=str(hard))


def potentials(data,blocks,cap_high,width=1):
    amp,nu,sd=angular_model(data); R=data['R']; W=source_kernel(cap_high); chol=np.linalg.cholesky(W)
    v=[]; uni=[]; pair={}
    for block in blocks:
        y=block.mix@chol; norm=np.linalg.norm(y,axis=-1,keepdims=True); y=y/np.where(norm>0,norm,1.)
        v.append(y*amp[block.edges][None,:,None]); uni.append(block.lp.copy())
    # Normalised angular Gaussian observation model conditional on empirical lengths (all off-diagonals).
    for i,bi in enumerate(blocks):
        for u,e in enumerate(bi.edges):
            for k,f in enumerate(bi.edges[:u]):
                err=R[e,f]-nu[e,f]-np.sum(v[i][:,u]*v[i][:,k],axis=1)
                uni[i]-=.5*(err/(width*sd[e,f]))**2
        for j,bj in enumerate(blocks[:i]):
            ll=np.zeros((len(bj.lp),len(bi.lp)))
            for u,e in enumerate(bi.edges):
                for k,f in enumerate(bj.edges):
                    err=R[e,f]-nu[e,f]-v[j][:,k]@v[i][:,u].T
                    ll-=.5*(err/(width*sd[e,f]))**2
            pair[j,i]=ll; pair[i,j]=ll.T
    return uni,pair


def smc(blocks,groups,uni,pair,n,rng,geometry=True):
    states=np.zeros((n,len(blocks)),np.int16); used=[]; logz=0.; miness=n
    if not geometry:
        for i,b in enumerate(blocks): states[:,i]=rng.choice(len(b.lp),n,p=np.exp(b.lp))
        return states,0.,float(n)
    for group in groups:
        if not used:
            a,b=group; lp=uni[a][:,None]+uni[b]+pair[a,b]; logz=logsumexp(lp)
            u=rng.choice(lp.size,n,p=softmax(lp,axis=None).ravel()); states[:,a],states[:,b]=np.unravel_index(u,lp.shape); used.extend(group); continue
        # Exact local sum over 37 or 37² states; chunking bounds memory independent of population size.
        logw=np.empty(n)
        for beg in range(0,n,128):
            sl=slice(beg,min(beg+128,n)); logits=[]
            for g in group:
                x=np.broadcast_to(uni[g],(sl.stop-beg,len(uni[g]))).copy()
                for u in used: x+=pair[u,g][states[sl,u]]
                logits.append(x)
            if len(group)==2:
                a,b=group; lp=(logits[0][:,:,None]+logits[1][:,None,:]+pair[a,b]).reshape(sl.stop-beg,-1)
            else: lp=logits[0]
            z=logsumexp(lp,axis=1); logw[sl]=z; cdf=np.cumsum(np.exp(lp-z[:,None]),axis=1)
            draw=np.sum(cdf<rng.random((len(z),1)),axis=1).clip(max=lp.shape[1]-1)
            if len(group)==2: states[sl,a],states[sl,b]=np.divmod(draw,len(uni[b]))
            else: states[sl,group[0]]=draw
        w=softmax(logw); logz+=logsumexp(logw)-np.log(n); ess=1/np.dot(w,w); miness=min(miness,ess)
        idx=np.searchsorted(np.cumsum(w),(rng.random()+np.arange(n))/n).clip(max=n-1); states=states[idx]; used.extend(group)
    return states,float(logz),float(miness)


def dumps(path,obj):
    path.write_text(json.dumps(obj,allow_nan=False,indent=1)+'\n')


def edge_label(row):
    return '+'.join(f'{TEA[s//len(CAP)]}:{CAP[s%len(CAP)]}:{int(row[s])}' for s in np.flatnonzero(row)) or 'none'


def summaries(data,blocks,runs,weights,output=True):
    # Exact integration over off-key singleton doses, joint particle path sums (NOT product of marginals).
    es=data['edges']; E=len(es); N=sum(len(st) for st in runs); w=np.concatenate([np.full(len(st),p/len(st)) for st,p in zip(runs,weights)])
    states=np.vstack(runs); x=np.empty((N,E,S),np.int16); edgep={}; keypath=set()
    absent=np.flatnonzero(~np.any(np.stack(list(data['keys'].values())).reshape(-1,len(TEA),len(CAP))>0,axis=(0,2)))
    for i,b in enumerate(blocks):
        bp=np.bincount(states[:,i],weights=w,minlength=len(b.lp));
        for k,e in enumerate(b.edges):
            x[:,e]=b.doses[states[:,i],k]; named=Counter({'none':0.})
            for row,p in zip(b.doses[:,k],bp):
                if np.any(row<0):
                    for q in D: named[edge_label(-q*row)]+=p/len(D)
                else: named[edge_label(row)]+=p
            for c,q in itertools.product(CAP,D):
                names=[f'{TEA[t]}:{c}:{q}' for t in absent]
                if any(n in named for n in names):
                    avg=sum(named[n] for n in names)/len(names)
                    for n in names: named[n]=avg
            edgep[es[e][1]]=dict(parent=es[e][0],child=es[e][1],labels={n:float(p) for n,p in sorted(named.items())})
            if len(b.edges)>1: keypath.add(e)
    cells={}; pp=[]
    for name,path in data['paths'].items():
        if 'henryac/'+name not in MAN['students']: continue
        a=np.maximum(x[:,path],0).sum(axis=1); m=(x[:,path]<0).sum(axis=1); z=(a+m)>0
        if name in data['keys']: assert (a==data['keys'][name]).all() and not m.any()
        p=np.clip(w@z,0,1); mean=a+m*np.mean(D); m1=w@mean; m2=w@(mean**2+m*np.var(D))
        for ci in range(len(CAP)):
            ix=absent*len(CAP)+ci
            for moment in (p,m1,m2): moment[ix]=moment[ix].mean()
        cm=np.divide(m1,p,out=np.zeros(S),where=p>0); sd=np.sqrt(np.maximum(0.,np.divide(m2,p,out=np.zeros(S),where=p>0)-cm**2))
        # Exact semantic 0/1 for support fixed across draws, and exact public-key doses.
        p=np.where(p>1-1e-13,1.,p)
        if name in data['keys'] or not path: cm=a[0]; sd=np.zeros(S)
        pp.append(p); cells['henryac/'+name]={c:{t:{'p':round(float(p[ti*len(CAP)+ci]),8),'dose_Mtok':round(float(cm[ti*len(CAP)+ci]),6),'dose_sd':round(float(sd[ti*len(CAP)+ci]),6)} for ti,t in enumerate(TEA)} for ci,c in enumerate(CAP)}
    return edgep,cells,np.array(pp)


def joint_draws(data,blocks,runs,weights,seed,filename,n=4096):
    rng=np.random.default_rng(seed); draw=rng.choice(len(runs),n,p=weights)
    state=np.stack([runs[k][rng.integers(len(runs[k]))] for k in draw]); x=np.zeros((n,len(data['edges']),S),np.uint16)
    for i,b in enumerate(blocks):
        v=b.doses[state[:,i]].copy(); ix=v<0; v[ix]=rng.choice(D,int(ix.sum())); x[:,b.edges]=v
    names=[name for name in data['paths'] if 'henryac/'+name in MAN['students']]
    y=np.stack([x[:,data['paths'][name]].sum(axis=1,dtype=np.uint16) for name in names],axis=1).reshape(n,len(names),len(TEA),len(CAP))
    absent=np.flatnonzero(~np.any(np.stack(list(data['keys'].values())).reshape(-1,len(TEA),len(CAP))>0,axis=(0,2)))
    for i in range(n): y[i,:,absent,:]=y[i,:,rng.permutation(absent),:]
    np.savez_compressed(filename,student=np.array(['henryac/'+s for s in names]),teacher=np.array(TEA),capability=np.array(CAP),dose_Mtok=y)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--particles',type=int,default=2048); ap.add_argument('--reps',type=int,default=6); ap.add_argument('--seed',type=int,default=6419); ap.add_argument('--strict',action='store_true'); ap.add_argument('--full',action='store_true'); ap.add_argument('--stratum',choices=['upper','embed']); ap.add_argument('--anonymous',type=float,default=.25); ap.add_argument('--width',type=float,default=1); ap.add_argument('--out',type=Path,default=OUT); args=ap.parse_args(); folder=args.out;folder.mkdir(parents=True,exist_ok=True)
    d=load_geometry(args.strict,args.stratum or args.full); blocks,groups,count=blocks_for(d,args.anonymous); seed=np.random.SeedSequence(args.seed); streams=iter(seed.spawn(2*args.reps+1)); runs=[]; zs=[]; ess=[]; split=[]
    for cf in [False,True]:
        uni,pair=potentials(d,blocks,cf,args.width)
        for rep in range(args.reps):
            st,z,ef=smc(blocks,groups,uni,pair,args.particles,np.random.default_rng(next(streams))); runs.append(st); zs.append(z); ess.append(ef); split.append(rep%2)
    w=softmax(zs); edges,cells,pp=summaries(d,blocks,runs,w)
    joint_draws(d,blocks,runs,w,args.seed+89,folder/'g12_joint_draws.npz')
    # No geometry comparator, same hard constraints and same prior.
    prior,_,_=smc(blocks,groups,None,None,args.particles*args.reps,np.random.default_rng(next(streams)),False)
    pe,pc,pr=summaries(d,blocks,[prior],[1]); halves=[]
    for g in [0,1]:
        ii=np.where(np.array(split)==g)[0]; halves.append(summaries(d,blocks,[runs[i] for i in ii],softmax(np.array(zs)[ii]))[2]);
    amp,nu,sd=angular_model(d); meta=dict(source=d['source'],strict=args.strict,seed=args.seed,particles=args.particles,reps=args.reps,hard_count=count,edge_count=len(edges),key_counts=[int(np.count_nonzero(v)) for v in d['keys'].values()],cosine_entries=len(edges)*(len(edges)-1)//2,likelihood_width=args.width,anonymous_prior=args.anonymous,p_cap_high=float(w[args.reps:].sum()),log_evidence_by_run=zs,min_incremental_ESS_by_run=ess,absolute_cell_change_vs_no_gram=dict(mean=float(abs(pp-pr).mean()),maximum=float(abs(pp-pr).max())),split_run_abs_cell_difference=dict(mean=float(abs(halves[0]-halves[1]).mean()),maximum=float(abs(halves[0]-halves[1]).max())),effective_signal_amplitude_by_depth={str(i):float(np.mean(amp[d['depth']==i])) for i in set(d['depth'])})
    dumps(folder/'g12_edge_posterior.json',dict(label_format='teacher:capability:dose_Mtok, + means joint mixture; none means no LISTED source. A missing label has zero sampled mass.',edges=edges)); dumps(folder/'g12_student_posterior.json',cells); dumps(folder/'g12_no_gram_student.json',pc); dumps(folder/'g12_no_gram_edges.json',pe); dumps(folder/'diagnostics.json',meta); print(json.dumps(meta),flush=True)

if __name__=='__main__': main()
