"""Rank-16 comparison on every matrix; report vectors separately using raw Gram.
Node: with geometry{,_strict}.json and g12_gram.npz in results/Superpose, set
CUDA_VISIBLE_DEVICES=2,3. For the merged panel below, use only edge contrasts with
endpoints present in the respective tier. Flattening rank factors (not weights)
vectorizes wgsim.factor_moments over all pairs with the same matrix shape.
"""
import json, os, sys
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import torch
import wg
from gram import inventory

ROOT=Path(os.environ['WG_ROOT']); OUT=ROOT/'results/Superpose'
sys.path.insert(0,str(ROOT/'agents/Dither')); import wgsim


def compute(args):
    gpu,names,rows,edges=args
    torch.cuda.set_device(gpu); dev=torch.device('cuda',gpu); torch.set_num_threads(1)
    total=np.zeros((len(edges),len(edges)), dtype=np.float64)
    for idx,n in enumerate(names):
        bits=[np.memmap(file,dtype='uint16',mode='c',offset=off,shape=shape) for row in rows for file,off,shape in [row[n]]]
        fac=[wgsim.denoise(bits[a],bits[b],device=dev,rank=16,seed=731) for a,b in edges]
        u,s,v=(torch.stack([f[i] for f in fac]) for i in range(3)); e,_,r=u.shape
        def inner(vec):
            z=vec.transpose(1,2).reshape(e*r,-1); return (z@z.T).reshape(e,r,e,r).permute(0,2,1,3)
        dots=(inner(u)*inner(v)*s[:,None,:,None]*s[None,:,None,:]).sum((2,3),dtype=torch.float64)
        # Direct agreement with the published package for a real off-diagonal, including near-zero cases.
        dp,x,y=wgsim.factor_moments(fac[0],fac[-1]); err=abs(dots[0,-1]-dp); assert float(err)<=1.e-5*float((x*y).sqrt())+1.e-15, (n,float(err))
        total+=dots.cpu().numpy()
        if idx%60==0: print('rank16 panel',gpu,idx+1,'/',len(names),flush=True)
    return total


def main():
    with np.load(OUT/'g12_gram.npz') as f: names=f['names'].tolist(); ids=f['ids'].tolist(); G=f['gram']
    rows=inventory(ids,names); mat=[n for n in names if len(rows[0][n][2])==2]; assert mat
    # Include first, second, subsequent observed increments, hub-to-public paths, and both hub deltas.
    # Fit each tier independently; evaluating duplicate contrasts once is just IO reuse.
    req={}
    for tag in ('','_strict'):
        geo=json.loads((OUT/f'geometry{tag}.json').read_text()); edges=[tuple(x) for x in geo['edges']]+[(ids[0],h) for h in geo['hubs']]
        for family in geo['chains']:
            for p in family:
                edges += [(p[0],s) for s in p[2:]]
        req[tag]=list(dict.fromkeys(edges))
    unique=list(dict.fromkeys(edge for es in req.values() for edge in es)); edges=[(ids.index(a),ids.index(b)) for a,b in unique]
    parts=[[],[]]; loads=[0,0]
    for n in sorted(mat,key=lambda n:-np.prod(rows[0][n][2])):
        i=int(np.argmin(loads)); parts[i].append(n); loads[i]+=np.prod(rows[0][n][2])
    with get_context('spawn').Pool(2) as pool: dot=sum(pool.map(compute,[(i,parts[i],rows,edges) for i in range(2)]))
    M=np.array([np.eye(len(ids))[b]-np.eye(len(ids))[a] for a,b in edges]); vec=M@G[:,:,[n not in set(mat) for n in names]].sum(2)@M.T; raw=M@G.sum(2)@M.T
    for tag,links in req.items():
        ix=[unique.index(e) for e in links]; cut=lambda g:g[np.ix_(ix,ix)]; keys=['gram_rank16_matrices','gram_vectors_raw','gram_raw']; part=OUT/f'denoised{tag}.part.npz'; dest=OUT/f'denoised{tag}.npz'; np.savez_compressed(part,edges=np.asarray(links),names_matrix=np.array(mat),rank=16,**{k:cut(g) for k,g in zip(keys,[dot,vec,raw])}); part.replace(dest)
    print('published denoised panels',len(mat),'matrices',flush=True)

if __name__=='__main__': main()
