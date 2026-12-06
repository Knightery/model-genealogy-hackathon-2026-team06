"""Exploratory single-snapshot rounded-restart falsifier, not a token counter.
Native-zero coordinates calibrate local update RMS within expert & block scale. Under K
comparable independent Gaussian update segments, the stored displacement at a nonzero
interior BF16 anchor is a K-fold convolution of rounded normals. Compare split fit.
No keys, siblings, true base or historical delta inputs. Counts are conditional on the
single-student block decoder. Negative/unstable results abstain, not a stream-count prior.
"""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.special import ndtr
from expert_replay import Snapshot,f32,LO,HI
from native_block import decode

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results/ThinkWeight'
PFX=('5ea7dc','397bf0','9e85d3','d13727','466465');CAP=4
# Displacements 0,1,2,>=3 BF16 ULPs; bins of local sigma/ULP on log2 scale.
EDGES=np.arange(-3,2.51,.25); CENTERS=2**((EDGES[1:]+EDGES[:-1])/2)


def unique_scale(w):
    m=w&32767;lo,hi=LO[m],HI[m];nz=(m!=0)&(lo<=hi); ma=np.where(nz,m,0).max(1)
    ls=LO[ma,None]+np.arange(4);valid=(ma[:,None]!=0)&(ls<=HI[ma,None]);
    vote=np.stack([np.sum(nz&(lo<=s[:,None])&(hi>=s[:,None]),1) for s in ls.T],axis=1)
    vote=np.where(valid,vote,-1);pk=vote.max(1);win=valid&(vote==pk[:,None])&(pk[:,None]>=4)
    return np.max(np.where(win,ls,-1000),axis=1),win.sum(1)==1


def sample(id,hub):
    path,=Path(hub).glob('models--henryac--'+id+'*/snapshots/*'); snap=Snapshot(path);rng=np.random.default_rng(94138)
    hist=np.zeros((2,24,2,len(CENTERS),CAP),np.int64);groups=np.zeros((2,24,2),int)
    for l in range(24):
        for p in range(2):
            width=45*(1+p)
            for exp in range(32):
                locs=rng.choice(90*width,8,replace=False)
                w=np.concatenate([snap.tile((l,p,exp,*divmod(int(a),width))).T for a in locs])
                q,tr,_,_,_=decode(w); ss,ok=unique_scale(w)
                for fold in (0,1):
                    group=np.arange(len(w))//64%2==fold
                    for s in np.unique(ss[group&ok]):
                        take=group&ok&(ss==s);qt=q[take]; wt=w[take]; mt=tr[take]; z=(f32(wt)-f32(qt)); mj=qt&32767
                        zmask=mt&(mj==0);vals=z[zmask]
                        if len(vals)<48:continue
                        # Use a robust scale, then a prespecified minimum gap rule to reduce zero-class truncation.
                        sigma=np.median(abs(vals))/.67448975
                        if sigma<=0 or sigma>.03125*2.**float(s):continue
                        candidate=mt&((mj&127)==64) # only symmetric interior anchors 1.5*2^a
                        e=((mj>>7)&255).astype(int)-127; h=np.exp2(e-7); ratio=sigma/h
                        bins=np.searchsorted(EDGES,np.log2(ratio),side='right')-1
                        valid=candidate&(bins>=0)&(bins<len(CENTERS))
                        d=np.minimum(3,np.rint(abs(z[valid])/h[valid])).astype(int)
                        c=np.bincount(bins[valid]*CAP+d,minlength=len(CENTERS)*CAP).reshape(-1,CAP)
                        hist[fold,l,p]+=c;groups[fold,l,p]+=bool(c.sum())
    return hist,groups


def pmf(k,a,law):
    parts=[]
    for ratio in CENTERS:
        sig=a*ratio/np.sqrt(k);m=np.arange(-120,121)
        if law=='gaussian':p=ndtr((m+.5)/sig)-ndtr((m-.5)/sig)
        else:
            def cdf(t):return .5+(.5*np.sign(t))*(-np.expm1(-np.abs(t)*np.sqrt(2)/sig))
            p=cdf(m+.5)-cdf(m-.5)
        p/=p.sum();x=p.copy()
        for _ in range(k-1):x=np.convolve(x,p)
        c=len(x)//2;bins=np.array([x[c],x[c-1]+x[c+1],x[c-2]+x[c+2],max(0,1-x[c-2:c+3].sum())]);parts.append(np.clip(bins,1e-25,1))
    return np.log(parts)


def fit(hist):
    H=hist.sum(axis=(1,2));n=H.sum(axis=(1,2));candidates=range(1,7);scales=np.exp2(np.arange(-2,2.01,.1));result={}
    for law in ('gaussian','laplace'):
        logp=np.stack([[pmf(k,a,law) for a in scales] for k in candidates]);acc=np.einsum('fbc,kabc->fka',H,logp)
        panels=[]
        for f in (0,1):
            ai=acc[f].argmax(1); row=np.arange(len(candidates)); held=acc[1-f,row,ai];choice=int(acc[f,row,ai].argmax())
            panels.append(dict(design_f=f,train_best_k=choice+1,holdout_best_k=int(held.argmax())+1,scale_per_k=scales[ai].tolist(),
                               holdout_logp_per_coord=(held/max(1,n[1-f])).tolist(),heldout_n=int(n[1-f]),
                               heldout_excess_vs_1=float((held[choice]-held[0])/max(1,n[1-f]))))
        result[law]=panels
    return result


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--student',required=True,choices=PFX);a.add_argument('--hub',default='/var/cache/genealogy-hackathon/hub');args=a.parse_args()
    h,g=sample(args.student,args.hub);out={'id':args.student,'method':'rounded-restart sensitivity, no calibration to other students; count != teacher count; do not use for dose',
        'heldout_rms_basis':'within fold/layer/expert/projection/native-scale median of recovered zero-origin absolute updates / .67449',
        'observations':int(h.sum()),'strata':int(g.sum()),'fits':fit(h),'by_projection':{p:fit(h[:,:,i:i+1]) for i,p in enumerate(('down','gate_up'))}}
    OUT.mkdir(exist_ok=True,parents=True);np.savez_compressed(OUT/f'restart_hist_{args.student}.npz',hist=h,edges=EDGES,strata=g);(OUT/f'restart_{args.student}.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n');print(args.student,out['observations'],{k:[x['holdout_best_k'] for x in v] for k,v in out['fits'].items()})

if __name__=='__main__':main()
