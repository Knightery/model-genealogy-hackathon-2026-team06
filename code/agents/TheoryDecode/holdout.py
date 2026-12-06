"""Withhold the entire dose vector for one public G12 path. Other public key stays visible."""
import argparse,json
import numpy as np
from scipy.special import softmax
from geometry import OUT, CAP, TEA, S, load_geometry
from decoder import A, Block, blocks_for, potentials, smc, summaries, dumps


def run(full=False,strict=False):
    out=[]; rng=np.random.default_rng(8734)
    for idx in range(2):
        d=load_geometry(full=full,strict=strict); name=list(d['keys'])[idx]; truth=d['keys'].pop(name)>0
        # Only use *location* of the withheld public checkpoint to form a proposal block, not its key shape.
        temp={**d,'keys':{**d['keys'],name:np.zeros(S,int)}}; bs,groups,_=blocks_for(temp); path=d['paths'][name]; assert bs[1].edges==path
        runs=[]; zs=[]; ps=[]; priors=[]; bank=1024
        for rep in range(4):
            m=np.zeros((bank,len(path),A)); x=np.zeros((bank,len(path),S),np.int16); hub=rng.choice([50,100,150,200,250],size=(bank,S))*(rng.random((bank,S))<.15); x[:,0]=hub; m[:,0,:S]=hub
            for k in range(1,len(path)):
                v=rng.choice(A+1,bank,p=[.60/S]*S+[.25/len(CAP)]*len(CAP)+[.15]); ii=np.arange(bank); m[ii[v<A],k,v[v<A]]=1; x[ii[v<S],k,v[v<S]]=-1
            bs[1]=Block(path,m,x,np.full(bank,-np.log(bank)))
            priors.append(np.any(x!=0,axis=1).mean(axis=0))
            for ch in [True,False]:
                u,p=potentials(d,bs,ch); state,z,_=smc(bs,groups,u,p,2048,rng); zs.append(z); ps.append(np.any(x[state[:,1]]!=0,axis=1).mean(axis=0))
        pred=softmax(zs)@np.stack(ps); null=np.mean(priors,axis=0)
        rec=dict(heldout=name,known_during_fit=list(d['keys']),true_positive=int(truth.sum()),true_negative=int((~truth).sum()),candidate_cells=S)
        for k,p in [('grammar_and_geometry',pred),('no_gram',null)]:
            ii=np.argsort(-p)[:5]; rec[k]=dict(top5_true=int(truth[ii].sum()),top5=[f'{TEA[s//len(CAP)]}:{CAP[s%len(CAP)]}' for s in ii],brier=float(np.mean((p-truth)**2)),positive_mean_p=float(p[truth].mean()),negative_mean_p=float(p[~truth].mean()),cell_p=p.tolist())
        out.append(rec)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');p.add_argument('--strict',action='store_true');args=p.parse_args();folder=OUT/'strict' if args.strict else OUT; result=run(args.full,args.strict); dumps(folder/'leave_one_key_out.json',result); print([(z['heldout'][:6],z['grammar_and_geometry']['top5_true'],z['grammar_and_geometry']['brier'],z['no_gram']['brier']) for z in result])
