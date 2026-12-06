"""CPU prep. Orthogonal completion using implicit Householder bases. No donor
or recipient features from val/test enter centering, rotation or scale.
"""
import argparse
import collections
import hashlib
import itertools
import json
import os
from pathlib import Path
import random

import torch

ROOT=Path(__file__).resolve().parent
OUT=Path(os.environ.get('SWAP_OUT','/home/team06/wg/results/PlatoSwap'))
SEED=24915


def make_swaps(rows,known,enc,split):
    # Within each relation derange FIRST ANSWER TOKEN classes (not merely strings).
    # If one class exceeds half the pool, subsample it; each src/dst then appears once.
    by=collections.defaultdict(lambda: collections.defaultdict(list)); rng=random.Random(SEED)
    for i,r in enumerate(rows):
        if r['split']==split and known[i]: by[(r['relation'],r['prefix'],r['suffix'])][enc[i]['ans'][0]].append(i)
    swaps=[]
    for rel,groups in sorted(by.items()):
        if len(groups)<2: continue
        buckets=[]
        for _,g in sorted(groups.items()): rng.shuffle(g); buckets.append(g)
        big=max(buckets,key=len); n=sum(map(len,buckets)); del big[n-len(big):]
        rng.shuffle(buckets); idx=sum(buckets,[]); shift=max(map(len,buckets)); targets=idx[shift:]+idx[:shift]
        for i,j in zip(idx,targets):
            assert enc[i]['ans'][0]!=enc[j]['ans'][0] and rows[i]['subject']!=rows[j]['subject']
            swaps.append((i,j))
    rng.shuffle(swaps)
    return swaps[:96] if split=='val' else swaps


def qr(data):
    # data is n x width; square part is min(n,width); Q remains implicit.
    h,tau=torch.geqrf(data.T.contiguous()); k=len(tau); r=h[:k].triu().contiguous()
    return h,tau,r


def coords(dec,z,transpose):
    h,t,_=dec; return torch.ormqr(h[:,:len(t)].contiguous(),t,z.contiguous(),left=True,transpose=transpose)


def aligned(qa,qb,z,perm=None):
    # X^T Y = Qa (Ra Rb^T) Qb^T. Extend the small polar factor with a
    # rectangular identity on the remaining null coordinates if n<min(widths).
    ra=qa[2]; rb=qb[2]; a=ra if perm is None else ra[:,perm]
    u,_,vt=torch.linalg.svd(a@rb.T, full_matrices=False)
    ka,kb=len(ra),len(rb); db=len(qb[0]); out=z.new_zeros(db,z.shape[1]); out[:kb]=vt.T@(u.T@z[:ka]); k=min(len(z)-ka,db-kb)
    if k: out[kb:kb+k]=z[ka:ka+k]
    return coords(qb,out,False).T


def haar_query(data,db,gen):
    # For the observed test/val query span only, draw an exact Haar frame in
    # max(widths) dimensions, then take the recipient coordinates. The query
    # QR is just an efficient way of applying a data-independent random map.
    da=data.shape[1]; d=max(da,db); _,r=torch.linalg.qr(data.T,mode='reduced')
    q,s=torch.linalg.qr(torch.randn(d,len(r),generator=gen),mode='reduced')
    q=q*torch.sign(s.diagonal()).unsqueeze(0); return (q[:db]@r).T


def prep(a,b):
    rows=[json.loads(s) for s in (ROOT/'facts.jsonl').read_text().splitlines()]
    n1,n2=[json.loads((OUT/f'native_{m}.json').read_text()) for m in (a,b)]
    assert n1['sha256']==n2['sha256']==hashlib.sha256((ROOT/'facts.jsonl').read_bytes()).hexdigest()
    known=[x and y for x,y in zip(n1['known'],n2['known'])]; assert len(known)==len(rows)
    train=[i for i,r in enumerate(rows) if r['split']=='train' and known[i]]
    val=make_swaps(rows,known,n2['encoded'],'val'); test=make_swaps(rows,known,n2['encoded'],'test')
    assert train and val and test,(a,b,len(train),len(val),len(test)); ids=[i for i,j in val+test]
    x,y=[torch.load(OUT/f'keys_{m}.pt',weights_only=True,mmap=True) for m in (a,b)]
    g=torch.Generator().manual_seed(SEED); perm=torch.randperm(len(train),generator=g)
    qx={}; qy={}
    for i,xx in x.items():
        xt=xx[train].float(); mx=xt.mean(0); xt-=mx; xx=xx[ids].float()-mx; q=qr(xt)
        qx[i]=(q,coords(q,xx.T,True),xx,xt.norm())
    for j,yy in y.items():
        yt=yy[train].float(); my=yt.mean(0); yt-=my; qy[j]=(qr(yt),my,yt.norm())
    dest=OUT/f'maps_{a}_{b}'; dest.mkdir(exist_ok=True)
    meta=dict(donor=a,recipient=b,ntrain=len(train),train=train,val=val,test=test,mutual=sum(known),seed=SEED,sha256=n1['sha256'],scales={})
    for i,j in itertools.product(qx,qy):
        qa,z,xx,norm=qx[i]; qb,my,normb=qy[j]; scale=normb/norm
        maps={k:(v*scale+my).bfloat16() for k,v in [('rot',aligned(qa,qb,z)),('shuffle',aligned(qa,qb,z,perm)),('random',haar_query(xx,len(my),g))]}
        meta['scales'][f'{i}_{j}']=float(scale); torch.save(maps,dest/f'{i}_{j}.pt')
    (dest/'meta.json').write_text(json.dumps(meta)); print(f'MAPPED {a}->{b} {len(train)}/{len(val)}/{len(test)}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('donor');p.add_argument('recipient');args=p.parse_args();prep(args.donor,args.recipient)
