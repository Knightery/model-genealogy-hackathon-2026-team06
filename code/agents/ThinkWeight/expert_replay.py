"""Decode signed BF16 residuals of ONE dense public O21 student; evaluate later, offline.

numpy + stdlib, no hub client. No answer keys. Commands: toy, extract, evaluate.
extract accepts only public students, not a base; evaluate accepts only its frozen
prediction file and a mounted dense dequantized public release. No validation
coordinates are used to estimate a magnitude floor. No fit to reference words.
"""
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

PUB={'397bf0':'397bf05a05d141c2a3460640ebe2f226','5ea7dc':'5ea7dcfd35dc4b9d82f3d8a801486928'}
SEED=512773
LAYERS=(2,8,14,20)
NAMES=('mlp.experts.down_proj','mlp.experts.gate_up_proj','self_attn.q_proj.weight')
SHAPES=((32,2880,2880),(32,2880,5760),(4096,2880))

def f32(u):
    return (np.asarray(u).astype(np.uint32)<<16).view(np.float32)

def bf(x):
    u=np.asarray(x,dtype=np.float32).view(np.uint32)
    return ((u+0x7fff+((u>>16)&1))>>16).astype(np.uint16)


def alphabet():
    # BF16 magnitude -> interval of valid E8M0 scale exponents. For a positive
    # native value the admissible exponents are consecutive (levels 1/2,1,2,4
    # or 1.5,3,6). Zero works at all scales; never use it as an inferred origin.
    lo=np.full(0x8000,200,dtype=np.int16); hi=-lo.copy(); lo[0],hi[0]=-127,127
    for e in range(-127,128):
        v=np.ldexp([.5,1,1.5,2,3,4,6],e); v=v[v<=float.fromhex('0x1.fep+127')]; c=bf(v)
        assert np.array_equal(f32(c),v)
        lo[c]=np.minimum(lo[c],e); hi[c]=np.maximum(hi[c],e)
    grid=np.flatnonzero(lo<=hi); val=f32(grid).astype(float)
    x=f32(np.arange(0x7f80)).astype(float); j=np.searchsorted(val,x).clip(1,len(grid)-1)
    l,r=x-val[j-1],val[j]-x; k=np.where(l<r,j-1,j); dist=abs(x-val[k]); gap=np.diff(val)
    near=(l!=r)&(k>0)&(k<len(grid)-1)&(x>=2.**-126)&(val[k]>=2.**-126)&(dist>0)
    near &= dist<=.25*np.minimum(gap[(k-1).clip(0,len(gap)-1)],gap[k.clip(0,len(gap)-1)])
    return grid[k].astype(np.uint16),near,lo,hi

Q,NEAR,LO,HI=alphabet()


def finite_words(a):
    if (a.dtype!=np.uint16 or np.any((a&0x7fff)>=0x7f80)): raise ValueError('requires finite raw BF16 words')


def predict(discovery,w):
    finite_words(discovery); finite_words(w)
    d=f32(discovery&0x7fff); d=d[d>=2.**-126]
    floor=float(np.median(d.astype(float))*.25) if d.size else np.inf
    mag=w&0x7fff; q=Q[mag]; active=NEAR[mag] & (f32(q)>=floor)
    q=q|(w&0x8000); guess=np.where(active,q,0).astype(np.uint16)
    residual=np.where(active,f32(w)-f32(q),np.float32(0))
    return guess,residual,floor


class Snapshot:
    def __init__(self,path):
        self.path=path; self.wm=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        if any('mlp.experts.' in n and n.endswith(('_scales','_blocks')) for n in self.wm):
            raise ValueError('packed checkpoint; supply an already dequantized, native-transposed BF16 snapshot')
        self.maps={}

    def tile(self,loc):
        l,p,e,i,j=map(int,loc); name=f'model.layers.{l}.{NAMES[p]}'; shape=SHAPES[p]
        if name not in self.maps:
            path=self.path/self.wm[name]
            with path.open('rb') as f:
                n=struct.unpack('<Q',f.read(8))[0]
                if not 0<n<=100_000_000: raise ValueError('invalid safetensors header')
                h=json.loads(f.read(n))[name]
            a,b=h['data_offsets']; offset=n+8
            if (h['dtype']!='BF16' or h['shape']!=list(shape) or not 0<=a<=b or
                b-a!=math.prod(shape)*2 or offset+b>path.stat().st_size): raise ValueError((name,h))
            self.maps[name]=np.memmap(path,'<u2',mode='r',shape=shape,offset=offset+a)
        mm=self.maps[name]; x=slice(i*32,(i+1)*32); y=slice(j*64,(j+1)*64)
        # Expert storage [E,input,output] after unpack+transpose. Standard Q storage [output,input].
        t=mm[e,x,y] if p!=2 else mm[y,x].T
        if t.shape!=(32,64): raise ValueError((loc,t.shape))
        return t


def plan():
    rng=np.random.default_rng(SEED)
    for l in LAYERS:
        for p,shape in enumerate(SHAPES):
            for e in range(32):
                # Q has no experts; split its 4096 outputs into 32 disjoint pseudo-expert panels.
                width=shape[-1]//64 if p!=2 else 2; offset=0 if p!=2 else 2*e
                def region(parity):
                    tiles=rng.choice(45*width,size=2,replace=False)
                    return [(l,p,e,2*int(t//width)+parity,offset+int(t%width)) for t in tiles]
                yield region(0),region(1)


def extract(a):
    (path,)=list(a.hub.glob(f'models--henryac--{PUB[a.student]}/snapshots/*'))
    snap=Snapshot(path); groups=[]; words=[]; guesses=[]; residuals=[]; floors=[]; discovery=[]
    for dl,vl in plan():
        d=np.stack([snap.tile(t) for t in dl]); w=np.stack([snap.tile(t) for t in vl]); q,r,f=predict(d,w)
        groups.extend(vl); words.extend(w); guesses.extend(q); residuals.extend(r); floors.append(f); discovery.extend(dl)
    np.savez_compressed(a.out,student=a.student,layout_version=1,snapshot=str(path),loc=groups,discovery_loc=discovery,
                        w=np.stack(words),q=np.stack(guesses),residual=np.stack(residuals),floor_by_group=floors)
    print('Frozen predictions (reference never opened):',a.out,len(groups),'validation tiles')


# Accumulate additive statistics. The null is the exact expectation over all
# permutations of signed predictions WITHIN the active set of each (layer, role,
# expert, |q|) stratum, not a cross-layer or global shuffle. Cosine denominators
# and squared norms stay fixed. No RNG or independence assumption needed.
FIELDS=('n','active','correct','base_zero_active','unchanged_active','sign_ok','true_nonzero','true_E','true_active_E','pred_E','dot','null_dot','null_correct')

def metrics(arr):
    a=dict(zip(FIELDS,arr)); de=a['true_E']; da=a['true_active_E']; pe=a['pred_E']; dot=a['dot']
    def ratio(x,y): return float(x/y) if y else None
    return dict(n=int(a['n']),active=int(a['active']),base_word_correct=int(a['correct']),precision=ratio(a['correct'],a['active']),
        base_zero_active=int(a['base_zero_active']),unchanged_active=int(a['unchanged_active']),true_nonzero=int(a['true_nonzero']),sign_correct=int(a['sign_ok']),
        cos_active=ratio(dot,math.sqrt(pe*da)),cos_full=ratio(dot,math.sqrt(pe*de)),capture_full=ratio(2*dot-pe,de),true_energy_on_active=ratio(da,de),
        matched_null_expected_correct=float(a['null_correct']),matched_null_precision=ratio(a['null_correct'],a['active']),
        matched_null_cos_full=ratio(a['null_dot'],math.sqrt(pe*de)),matched_null_capture_full=ratio(2*a['null_dot']-pe,de))


def score(w,q,r,b):
    finite_words(b); active=q!=0
    d=f32(w).astype(float)-f32(b).astype(float); da=d[active]; h=r[active].astype(float); s=b[active]; m=q[active]&0x7fff
    null_dot=null_correct=0.
    for code in np.unique(m):
        use=m==code; hh=h[use]; dd=da[use]; n=len(hh); null_dot+=hh.sum()*dd.sum()/n
        pred,nh=np.unique(hh,return_counts=True); true,nt=np.unique(dd,return_counts=True)
        _,a,c=np.intersect1d(pred,true,assume_unique=True,return_indices=True); null_correct+=float(nh[a]@nt[c])/n
    return np.array([w.size,len(h),np.count_nonzero(q[active]==s),np.count_nonzero((s&0x7fff)==0),np.count_nonzero(da==0),np.count_nonzero(np.sign(h)==np.sign(da)),
                     np.count_nonzero(d),np.sum(d*d),da@da,h@h,h@da,null_dot,null_correct],dtype=float)


def native_blocks(b):
    mag=b&0x7fff  # b is (tile,input,output); each [:, :, output] has one exponent
    if not np.all(LO[mag].max(axis=1)<=HI[mag].min(axis=1)):
        raise ValueError('reference is not on native 32-input shared-scale grid: stop, check release/layout')


def reduce_groups(groups):
    # Two comparisons: (i) full prespecified panel, including abstentions; (ii) equal-sized ACTIVE
    # samples of expert and Q of each |q| at the same layer and (pseudo-)expert. The latter is
    # conditional precision/cosine, NOT unconditional coverage. Sampling independent of base.
    tot={k:np.zeros(len(FIELDS)) for k in ('expert','q_placebo','expert_matched_active','q_matched_active')}
    detail={}; paired={}; rng=np.random.default_rng(SEED+1)
    for l,p,e,w,q,r,b in groups:
        k='expert' if p<2 else 'q_placebo'; z=score(w,q,r,b); tot[k]+=z; detail[f'{l}:{NAMES[p]}:{e}']=metrics(z)
        g=paired.setdefault((l,e),{}); g[p]=tuple(x.ravel() for x in (w,q,r,b))
        if len(g)==3:
            ex=[np.concatenate((x,y)) for x,y in zip(g[0],g[1])]; pl=g[2]; em=ex[1]&0x7fff; pm=pl[1]&0x7fff; ai=[]; bi=[]
            for mag in np.intersect1d(em[em!=0],pm[pm!=0]):
                x=np.flatnonzero(em==mag); y=np.flatnonzero(pm==mag); n=min(len(x),len(y))
                ai.extend(rng.choice(x,n,replace=False)); bi.extend(rng.choice(y,n,replace=False))
            if ai:
                # Keep projection separate when building the expert permutation null.
                ai=np.asarray(ai); cut=len(g[0][0]); bi=np.asarray(bi)
                for idx in (ai[ai<cut],ai[ai>=cut]):
                    tot['expert_matched_active']+=score(*(x[idx] for x in ex))
                tot['q_matched_active']+=score(*(x[bi] for x in pl))
            del paired[(l,e)]
    if paired: raise ValueError('incomplete layer/expert panel')
    return dict(scores={k:metrics(v) for k,v in tot.items()},group_order='layer:role:expert (Q pseudo-expert)',by_group=detail)


def evaluate(a):
    if 'models--unsloth--gpt-oss-20b-BF16' not in a.reference.parts: raise ValueError('requires mounted unsloth/gpt-oss-20b-BF16 public release')
    snap=Snapshot(a.reference)
    with np.load(a.frozen,allow_pickle=False) as z:
        stu=str(z['student']); assert stu in PUB and int(z['layout_version'])==1
        loc,w,q,r=(z[k] for k in ('loc','w','q','residual'))
        plans=list(plan()); assert np.array_equal(loc,[row for _,v in plans for row in v])
        assert np.array_equal(z['discovery_loc'],[row for d,_ in plans for row in d]); assert w.shape==q.shape==r.shape==(len(loc),32,64)
        if not np.array_equal(r,np.where(q!=0,f32(w)-f32(q),0)): raise ValueError('inconsistent frozen residual')
    def ref_groups():
        for i in range(0,len(loc),2):
            l,p,e=loc[i,:3]; ss=slice(i,i+2); b=np.stack([snap.tile(t) for t in loc[ss]]); finite_words(b)
            if p!=2: native_blocks(b)
            yield l,p,e,w[ss],q[ss],r[ss],b
    return dict(mode='heldout_public_release_validation',student=stu,reference=str(a.reference),n_native_blocks_checked=int((loc[:,1]!=2).sum()*64),**reduce_groups(ref_groups()))


def toy():
    def group_stream(case):
        rng=np.random.default_rng(SEED+2)
        for l in (2,8):
            for p in range(3):
                for e in (0,1):
                    # Separate even/odd tiles simulated independently; same point mass at 0, scales and units for Q placebo.
                    scales=np.exp2(rng.integers(-11,-4,size=(4,1,64)).astype(float))
                    lev=rng.choice([0,.5,1,1.5,2,3,4,6],size=(4,32,64))*rng.choice([-1,1],size=(4,32,64))
                    plain=rng.normal(0,2.5,(4,32,64)); plain[lev==0]=0
                    b=bf((plain if (p==2 or case=='plain_BF16_small') else lev)*scales)
                    if p!=2 and case!='plain_BF16_small': native_blocks(b)
                    u=f32(b).astype(float); # fixed draw schedule across conditions
                    eps=rng.uniform(-1,1,u.shape)*np.maximum(abs(u),scales); eps[rng.random(u.shape)<.25]=0
                    gain={'native_exact':0,'native_small':.02,'native_large':.65,'plain_BF16_small':.02}[case]
                    w=bf(u+eps*gain); q,r,_=predict(w[:2],w[2:]); yield l,p,e,w[2:],q,r,b[2:]
    return dict(mode='synthetic_only',seed=SEED+2,cases={case:reduce_groups(group_stream(case))['scores'] for case in ('native_exact','native_small','native_large','plain_BF16_small')})


def main():
    ap=argparse.ArgumentParser(description=__doc__); subs=ap.add_subparsers(dest='cmd',required=True)
    t=subs.add_parser('toy'); t.add_argument('--out',required=True,type=Path)
    f=subs.add_parser('extract'); f.add_argument('--student',required=True,choices=PUB); f.add_argument('--hub',default=Path('/var/cache/genealogy-hackathon/hub'),type=Path); f.add_argument('--out',required=True,type=Path)
    v=subs.add_parser('evaluate'); v.add_argument('--frozen',required=True,type=Path); v.add_argument('--reference',required=True,type=Path); v.add_argument('--out',required=True,type=Path)
    a=ap.parse_args()
    if a.cmd=='extract': extract(a); return
    out=toy() if a.cmd=='toy' else evaluate(a); a.out.write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    print(a.out)

if __name__=='__main__': main()
