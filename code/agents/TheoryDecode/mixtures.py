"""Sensitivity decoder allowing EVERY subset of the 32 sources on EVERY post-hub edge.
Independent random quadrature banks per replicate; analytically conditioned priors, same Gram score.
"""
import argparse,itertools,math,json
from collections import Counter
import numpy as np
from scipy.special import softmax
from scipy.stats import binom
from geometry import OUT,CAP,TEA,S,load_geometry
from decoder import Block,A,D,blocks_for,potentials,smc,summaries,dumps,joint_draws

P=1-.4**(1/S)


def fill_anon(m,x,rng):
    ix=np.flatnonzero(~np.any(x,axis=1)&(rng.random(len(m))<.25/.4)); m[ix,rng.integers(S,A,size=len(ix))]=1


def key_bank(es,key,rng,n):
    x=np.zeros((n,len(es),S),np.int16)
    for s in np.flatnonzero(key):
        allowed=[]; w=[]
        for combo in itertools.product((0,*D),repeat=len(es)-1):
            h=key[s]-sum(combo)
            if h<0: continue
            allowed.append((h,*combo)); w.append((.85 if h==0 else .15/5)*math.prod(P/3 if q else (1-P) for q in combo))
        x[:,:,s]=np.array(allowed)[rng.choice(len(w),n,p=np.array(w)/sum(w))]
    m=np.pad(x,((0,0),(0,0),(0,A-S))).astype(float)
    for i in range(1,len(es)): fill_anon(m[:,i],x[:,i],rng)
    return Block(es,m,x,np.full(n,-np.log(n)))


def free_bank(e,rng,nmix):
    # Stratify by K=0,1,>=2. No subset or legal dose vector excluded by the proposal.
    ks=np.arange(2,S+1); pm=binom.pmf(ks,S,P); n=1+len(CAP)+S+nmix
    x=np.zeros((n,1,S),np.int16); m=np.zeros((n,1,A)); nw=1+len(CAP)
    m[1:nw,0,S:]=np.eye(len(CAP)); x[nw:nw+S,0]=-np.eye(S,dtype=np.int16); m[nw:nw+S,0,:S]=np.eye(S)
    for i,k in enumerate(rng.choice(ks,nmix,p=pm/pm.sum()),start=nw+S):
        s=rng.choice(S,k,replace=False); x[i,0,s]=rng.choice(D,k); m[i,0,:S]=x[i,0]
    w=np.r_[.15,[.25/len(CAP)]*len(CAP),[binom.pmf(1,S,P)/S]*S,[pm.sum()/nmix]*nmix]; assert abs(w.sum()-1)<1e-12
    return Block([e],m,x,np.log(w))


def sym_mix(d,edges):
    absent=np.flatnonzero(~np.any(np.stack(list(d['keys'].values())).reshape(-1,len(TEA),len(CAP))>0,axis=(0,2))); absent=[TEA[t] for t in absent]; perms=list(itertools.permutations(absent))
    for entry in edges.values():
        counts=Counter()
        for name,p in entry['labels'].items():
            if '+' not in name: counts[name]+=p; continue
            parts=[n.split(':') for n in name.split('+')]
            for a in perms:
                rename=dict(zip(absent,a)); triples=sorted([(rename.get(t,t),c,q) for t,c,q in parts],key=lambda a:(TEA.index(a[0]),CAP.index(a[1])))
                counts['+'.join(':'.join(v) for v in triples)]+=p/len(perms)
        entry['labels']=dict(counts)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--particles',type=int,default=768);ap.add_argument('--reps',type=int,default=6);ap.add_argument('--mixture-bank',type=int,default=64);ap.add_argument('--key-bank',type=int,default=512);args=ap.parse_args()
    folder=OUT/'mixtures';folder.mkdir(exist_ok=True);d=load_geometry(full=True); layout,groups,_=blocks_for(d); rng=np.random.default_rng(76111); runs=[]; banks=[]; zs=[]; esses=[]
    keys=list(d['keys'].values())
    for rep in range(args.reps):
        bs=[key_bank(b.edges,keys[i],rng,args.key_bank) if i<2 else free_bank(b.edges[0],rng,args.mixture_bank) for i,b in enumerate(layout)]; banks.append(bs)
        for high in [False,True]:
            u,p=potentials(d,bs,high); st,z,ess=smc(bs,groups,u,p,args.particles,rng); runs.append((st.astype(int)+rep*np.array([len(b.lp) for b in bs])).astype(np.int16)); zs.append(z); esses.append(ess); del p,u
    blocks=[Block(layout[i].edges,*(np.concatenate([getattr(b[i],k) for b in banks],axis=0) for k in ['mix','doses','lp'])) for i in range(len(layout))]; w=softmax(zs)
    ep,sp,_=summaries(d,blocks,runs,w); sym_mix(d,ep); split=[]
    for r in [0,1]:
        ii=np.where((np.arange(len(runs))//2)%2==r)[0]; split.append(summaries(d,blocks,[runs[i] for i in ii],softmax(np.array(zs)[ii]))[2]);
    joint_draws(d,blocks,runs,w,3113,folder/'g12_joint_draws.npz'); dumps(folder/'g12_edge_posterior.json',dict(label_format='joint listed mixture; + joins cells, none = empty support; unlisted is nuisance',edges=ep)); dumps(folder/'g12_student_posterior.json',sp)
    delta=np.abs(split[0]-split[1]); result=dict(hard_count=str((6*11**4)**2*4**(32*23)),conditional_path_law='factorize by source; assign post-hub positive independently with p=1-0.4^(1/32); hub prior same as sparse decoder',particles=args.particles,reps=args.reps,mixture_bank=args.mixture_bank,key_bank=args.key_bank,p_cap_high=float(w[1::2].sum()),evidence_by_run=zs,ess_by_run=esses,model_run_weights=w.tolist(),split_abs_cell_difference=[float(delta.mean()),float(delta.max())]); dumps(folder/'diagnostics.json',result);print(json.dumps(result))

if __name__=='__main__':main()
