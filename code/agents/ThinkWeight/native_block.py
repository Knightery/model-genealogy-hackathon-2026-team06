"""Single-student MXFP4 block decoder, CPU; numerical zero is canonical (+0) if accepted.

`decode(w)` takes finite BF16 words [blocks,32] along the NATIVE input axis and returns
(final_words, accepted, unambiguous, n_winning_scales, n_anchor_votes). `accepted` includes
unchanged words. Abstentions keep the input byte for byte. Requires no reference weights.
"""
import numpy as np
from expert_replay import LO, HI, bf, f32

LEVEL=np.array([0,.5,1,1.5,2,3,4,6],dtype=np.float64)
GAP=np.array([.5,.5,.5,.5,.5,1,1,2],dtype=np.float64)
MID=.5*(LEVEL[1:]+LEVEL[:-1])


def decode(w):
    w=np.asarray(w)
    if w.dtype!=np.uint16 or w.ndim!=2 or w.shape[1]!=32:raise ValueError('expected uint16 [blocks,32]')
    mag=w&0x7fff
    if np.any(mag>=0x7f80): raise ValueError('nonfinite expert word')
    lo,hi=LO[mag],HI[mag]; on=(mag!=0)&(lo<=hi)
    anchor=np.where(on,mag,0).max(axis=1)
    lo_a,hi_a=LO[anchor],HI[anchor]
    # A nonzero dyadic word is compatible with <=4 consecutive native E8M0 exponents.
    exps=lo_a[:,None]+np.arange(4,dtype=np.int16); ok=(anchor[:,None]!=0)&(exps<=hi_a[:,None]);
    votes=np.stack([((lo<=exps[:,i,None])&(hi>=exps[:,i,None])&on).sum(1) for i in range(4)],axis=1)
    votes=np.where(ok,votes,-1); peak=votes.max(1); win=(votes==peak[:,None])&(peak[:,None]>=4)
    count=win.sum(1); val=f32(mag).astype(np.float64); first=np.zeros_like(w); any_=np.zeros(len(w),bool)
    unamb=np.broadcast_to(count[:,None]>0,w.shape).copy(); trust=unamb.copy()
    for j in range(4):
        ix=np.flatnonzero(win[:,j]);
        if not ix.size:continue
        s=np.exp2(exps[ix,j].astype(float))[:,None]; rel=val[ix]/s
        k=np.searchsorted(MID,rel); center=LEVEL[k]; dist=np.abs(rel-center)
        q=bf(center*s); finite=q<0x7f80
        q=np.where(q==0,0,q|(w[ix]&0x8000)).astype(np.uint16)
        # `searchsorted` chooses left at a midpoint. Such a tie is not a unique nearest code.
        tie=(k<len(MID))&(rel==MID[k.clip(0,len(MID)-1)])
        unamb[ix]&=finite&~tie&(~any_[ix,None]|(first[ix]==q))
        trust[ix]&=dist<=.25*GAP[k]
        first[ix]=np.where(any_[ix,None],first[ix],q);any_[ix]=True
    trust&=unamb
    return np.where(trust,first,w).astype(np.uint16),trust,unamb,count,peak
