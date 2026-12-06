"""Estimate IP/energy biases on actual bf16 lattices for disjoint checkpoint pairs.
Uses low-|W| pilots on disjoint coordinates from the measurement. See replay.py for
adjacent-pair pilots. The low-weight extrapolation is an assumption, not ground truth.
"""
import json
import numpy as np
import torch
import wg
from replay import ROOT, OUT, NAMES, EDGES, BASE, HUBS, TREE, IDS, strict_edges, load, q, mm3, cos


def sim(w,u,g,model):
    if model=='threshold': return q(w+u)-w
    bits=w.bfloat16()
    low=(torch.nextafter(bits,torch.full_like(bits,-float('inf'))).float()-w)/2
    high=(torch.nextafter(bits,torch.full_like(bits,float('inf'))).float()-w)/2
    z=w+low+(high-low)*torch.rand(len(w),generator=g,device='cuda')
    return q(torch.where(q(z)==w,z,w)+u)-w


def run():
    N=2**18; frac=.032; edge_sets={'full':EDGES,'strict':strict_edges()}; raw={}
    if not EDGES: del edge_sets['full']
    for mi,name in enumerate(NAMES):
        _,mm=wg.load_raw(HUBS[0],name); count=mm.size; del mm
        z=load(name,np.random.default_rng(9100+mi).choice(count,N,replace=False),[*IDS,BASE]); scale=z[BASE].double().square().mean()
        raw[name]={}
        for tier,edges in edge_sets.items():
            A,B=[[e for e in edges if e[0]==h] for h in HUBS]
            for i,(a,b) in enumerate(A):
                for j,(c,d) in enumerate(B):
                    g=torch.Generator(device='cuda').manual_seed(9100+100*mi+4*i+j)
                    key=f'{a[:6]}>{b[:6]}:{c[:6]}>{d[:6]}'
                    p,r=z[a],z[c]; x,y=z[b]-p,z[d]-r; n=N//2
                    pw=torch.maximum(p.abs(),r.abs()); use=pw[:n]<=torch.quantile(pw[:n],frac)
                    U,V=x[:n][use],y[:n][use]; ix=torch.randint(len(U),(n,),generator=g,device='cuda'); u,v=U[ix],V[ix]
                    obs=mm3(x[n:],y[n:]); pilot=mm3(u,v); res={'observed':(obs/scale).tolist(),'pilot':(pilot/scale).tolist(),'n':n,'n_pilot':len(U)}
                    for model in ('threshold','dither'):
                        fx=sim(p[n:],u,g,model); fy=sim(r[n:],v,g,model); pred=mm3(fx,fy)
                        res[model+'_predicted']=(pred/scale).tolist(); res[model+'_corrected']=((obs+pilot-pred)/scale).tolist()
                    raw[name].setdefault(tier,{})[key]=res
    out={'seed':9100,'sample_n_per_matrix':N,'fraction':frac,'by_matrix':raw,'pairs':{}}
    for tier in edge_sets:
        out['pairs'][tier]={}
        for k,res in raw[NAMES[0]][tier].items():
            row={}
            for method in ('observed','pilot','threshold_predicted','dither_predicted','threshold_corrected','dither_corrected'):
                m=np.mean([raw[name][tier][k][method] for name in NAMES],axis=0)
                row[method]={'moments':m.tolist(),'cosine':cos(m) if m[0]>0 and m[2]>0 else None}
            out['pairs'][tier][k]=row
    (OUT/'products.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False)); print('saved products')

if __name__=='__main__': run()
