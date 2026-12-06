"""Replay two bf16 saves using held-out small-|W| increments as high-resolution donors.
Run from ~/wg, CUDA_VISIBLE_DEVICES=1, source env.sh first. No model execution.
"""
from pathlib import Path
import json
import os
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
import torch
import wg
from wgsim import widen, parent_ulp

ROOT = Path(wg.ROOT)
OUT = ROOT/'results/Dither'
if os.environ.get('DITHER_SCORED_ONLY') == '1':
    # The two scored hubs are specified targets; the scored tree is inferred below.
    fam = wg.families()['G12']; BASE = fam['control']
    TREE = {'nodes': {i:{'split':s} for i,s in fam['split'].items() if i != BASE and s != 'non-challenge'}}
    HUBS = [next(i for i in TREE['nodes'] if i.startswith(prefix)) for prefix in ('c6777c','7bb2db')]
    EDGES = []; OUT = OUT/'scored_only'; OUT.mkdir(exist_ok=True)
else:
    TREE = json.loads((ROOT/'results/shared/g12_tree_prior.json').read_text())
    BASE = TREE['base']; HUBS = list(TREE['hubs'].values()); EDGES = [(e['parent'],e['child']) for e in TREE['edges']]
NAMES = [f'model.layers.{i}.self_attn.{m}_proj.weight' for i in (4,16,28,40) for m in ('q','k')] + ['model.layers.22.mlp.down_proj.weight']
N = 2**20; SEED = 1717
IDS = sorted(TREE['nodes']); SCORED = sorted(i for i in IDS if TREE['nodes'][i]['split'] != 'non-challenge')


def load(name, indices, ids):
    tensors = {}
    for i in ids:
        n = name.replace('model.', 'model.language_model.', 1) if i==BASE else name
        dtype, mm = wg.load_raw(i,n)
        assert dtype=='BF16' and np.isfinite(wg.bf16_to_f32(np.array([mm.flat[0]]))).all()
        sample = np.ascontiguousarray(mm.ravel()[indices]); del mm
        tensors[i] = widen(sample, device='cuda')
        if not torch.isfinite(tensors[i]).all(): raise ValueError(n)
    return tensors


def strict_edges():
    # No intermediates or prior edges, only the two specified scored hubs.
    D = np.zeros((len(SCORED),len(SCORED)))
    for m, name in enumerate(NAMES):
        _, mm = wg.load_raw(HUBS[0],name); count = mm.size; del mm
        ix = np.sort(np.random.default_rng(SEED+100+m).choice(count, 16384, replace=False))
        z = load(name,ix,[*SCORED,BASE]); scale = z[BASE].square().mean()
        ds = torch.stack([z[k]-z[BASE] for k in SCORED]); D += (torch.cdist(ds,ds,compute_mode='donot_use_mm_for_euclid_dist').square()/len(ix)/scale).cpu().numpy()
    a,b = (SCORED.index(h) for h in HUBS); ed=[]
    for hi,h in enumerate((a,b)):
        sub = np.flatnonzero(np.argmin(D[:,[a,b]],axis=1)==hi)
        T=minimum_spanning_tree(D[np.ix_(sub,sub)]*1e6)
        order,pred=breadth_first_order(T,int(np.flatnonzero(sub==h)[0]),directed=False)
        ed.extend((SCORED[sub[pred[c]]],SCORED[sub[c]]) for c in order[1:])
    return ed


def triples(ed):
    return [(a,b,c) for a,b in ed if a in HUBS for bp,c in ed if b==bp]


def mm3(x,y): return torch.stack([(x*x).double().mean(), (x*y).double().mean(), (y*y).double().mean()])
def record(x,y,scale): return (mm3(x,y)/scale).tolist()
def cos(tt): return float(tt[1]/np.sqrt(tt[0]*tt[2])) if tt[0]*tt[2]>0 else None


def q(x): return x.bfloat16().float()

def one(a,b,c,scale,frac,seed):
    g=torch.Generator(device='cuda').manual_seed(seed)
    # Independent calibration/test coordinates selected by random permutation in run().
    n = len(a)//2; aw=a[:n]; lo = torch.quantile(aw.abs(),frac)
    sel = aw.abs() <= lo
    U,V=(b[:n]-aw)[sel],(c[:n]-b[:n])[sel]
    w=a[n:]; x=b[n:]-w; y=c[n:]-b[n:]
    j=torch.randint(len(U),(len(w),),generator=g,device='cuda'); u,v=U[j],V[j]
    signs = 2*torch.randint(2,(len(w),),generator=g,device='cuda')-1
    # Sample uniform in the parent Voronoi cell incl. asymmetric binade boundaries.
    bits=w.bfloat16(); h=parent_ulp(bits)
    left=(w-torch.nextafter(bits,torch.full_like(bits,-float('inf'))).float())/2
    right=(torch.nextafter(bits,torch.full_like(bits,float('inf'))).float()-w)/2
    phase = -left+(left+right)*torch.rand(len(w),generator=g,device='cuda')
    # torch.float32 arithmetic can produce an isolated tie exactly on a boundary.
    latent=w+phase; latent=torch.where(q(latent)==w,latent,w)
    masks={'all':torch.ones_like(w,dtype=torch.bool),'coarsest_quartile':w.abs()>=torch.quantile(w.abs(),.75),'finest':w.abs()<=lo}
    runs={}
    def save(key,xx,yy):
        runs[key]={k:{'m':record(xx[t],yy[t],scale),'flip':[xx[t].ne(0).double().mean().item(),yy[t].ne(0).double().mean().item()],'n':int(t.sum())} for k,t in masks.items()}
    save('observed',x,y); save('pilot',u,v)
    for start,z in [('dither',latent),('threshold',w)]:
        c1=q(z+u); d1=c1-w
        for cont,init in [('continue',z+u),('reset',c1)]:
            for corr,d2 in [('paired',v),('signnull',v*signs)]:
                save(start+'_'+cont+'_'+corr,d1,q(init+d2)-c1)
    return {'donor_n':int(sel.sum()),'cutoff_abs_parent':lo.item(),'donor_relative_rms':[t.square().mean().sqrt().item()/scale**.5 for t in (U,V)],'results':runs}


def pair_sample(z,a,b,c,d,scale):
    x,y=z[b]-z[a],z[d]-z[c]; p=torch.maximum(z[a].abs(),z[c].abs()); rows={}
    for frac in (.016,.032,.064,.125,.25,.5,1.):
        keep=p<=torch.quantile(p,frac); rows[str(frac)]={'moments':record(x[keep],y[keep],scale),'n':int(keep.sum())}
    return rows


def run():
    se = strict_edges(); tr = {'full':triples(EDGES),'strict':triples(se)}
    raw={'seed':SEED,'sample_n_per_matrix':N,'strict_tree':[[a[:6],b[:6]] for a,b in se],'triples':{t:['>'.join(k[:6] for k in tup) for tup in ls] for t,ls in tr.items()},'by_matrix':{},'pairs':{}}
    for i,name in enumerate(NAMES):
        _, mm=wg.load_raw(HUBS[0],name); count=mm.size; del mm
        ix=np.random.default_rng(SEED+i).choice(count,N,replace=False)
        z=load(name,ix,[*IDS,BASE]); scale=z[BASE].double().square().mean().item()
        print('matrix',i,name,flush=True)
        raw['by_matrix'][name]={}; raw['pairs'][name]={}
        for j,(a,b,c) in enumerate(sorted(set(tr['full']+tr['strict']))):
            k='>'.join(s[:6] for s in (a,b,c)); raw['by_matrix'][name][k]={str(fr):one(z[a],z[b],z[c],scale,fr,87000+i*100+j) for fr in (.016,.032,.064)}
        for tier, edges in [('full',EDGES),('strict',se)]:
            cross=[(a,b,c,d) for a,b in edges if a==HUBS[0] for c,d in edges if c==HUBS[1]]
            raw['pairs'][name][tier]={f'{a[:6]}>{b[:6]}:{c[:6]}>{d[:6]}':pair_sample(z,a,b,c,d,scale) for a,b,c,d in cross}
    import gzip
    with gzip.open(OUT/'replay_raw.json.gz','wt') as f: json.dump(raw,f,separators=(',',':'),allow_nan=False)
    out={'seed':SEED,'sample_n_per_matrix':N,'strict_tree':raw['strict_tree'],'runs':{},'pairs':{}}
    for tier,ks in raw['triples'].items():
        out['runs'][tier]={}
        for k in ks:
            out['runs'][tier][k]={}
            for fr in ('.016','.032','.064'):
                rr=[raw['by_matrix'][m][k]['0'+fr]['results'] for m in NAMES]
                out['runs'][tier][k][fr]={}
                for model,d in rr[0].items():
                    by={}
                    for mask in d:
                        moments=np.mean([r[model][mask]['m'] for r in rr],axis=0)
                        by[mask]={'cos':cos(moments),'rms':np.sqrt(moments[[0,2]]).tolist(),'ip':moments[1],'flip':np.mean([r[model][mask]['flip'] for r in rr],axis=0).tolist()}
                    out['runs'][tier][k][fr][model]=by
        out['pairs'][tier]={}
        for k,v in raw['pairs'][NAMES[0]][tier].items():
            row={}
            for fr in v:
                moments=np.mean([raw['pairs'][m][tier][k][fr]['moments'] for m in NAMES],axis=0)
                row[fr]={'cosine':cos(moments),'moments':moments.tolist()}
            out['pairs'][tier][k]=row
    (OUT/'replay.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False))
    print('saved replay files',flush=True)

if __name__=='__main__': run()
