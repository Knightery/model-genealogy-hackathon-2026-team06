"""Score a G31 parent's response-loss descent directions against its direct child steps."""
import argparse
import json
import mmap
import os
import numpy as np
import torch
from safetensors import safe_open
from G31_gradient import CAPS, EDGES, R, dump, snap


def weights(repo, name):
    ps=snap(repo); wm=json.loads((ps/'model.safetensors.index.json').read_text())['weight_map']
    if name not in wm: name=name.replace('model.language_model.layers.', 'model.layers.', 1)
    with safe_open(ps/wm[name], framework='pt',device='cpu') as sf:
        return sf.get_tensor(name).flatten()


def score(parent):
    torch.set_num_threads(8)
    d=R/f'G31_grads_{parent}'; meta=json.loads((d/'meta.json').read_text()); kids=EDGES[parent]
    teachers=sorted(f.name.removesuffix('__IF.json') for f in d.glob('*__IF.json')); assert len(teachers)==8
    sources=[(t,c) for c in CAPS for t in teachers]; D=meta['parameter_count']
    stats=[json.loads((d/f'{t}__{c}.json').read_text()) for t,c in sources]
    assert all(s['nex']==len(s['examples'])==60 and s['ntok']>0 for s in stats)
    for cap in CAPS:
        ids=[{e['id'] for e in s['examples']} for s in stats if s['cap']==cap]
        assert len(ids)==8 and all(i==ids[0] for i in ids)
    gradmaps=[np.load(d/f'{t}__{c}.npy',mmap_mode='r') for t,c in sources]; assert all(m.shape==(D,) and m.dtype==np.float32 for m in gradmaps)
    # File-backed pages are dropped after each parameter. Float64 CPU reduction leaves GPU free for the next parent.
    K=len(kids); S=len(sources); dev='cpu'; rawdot=torch.zeros((S,K),device=dev,dtype=torch.float64); condot=torch.zeros_like(rawdot)
    raw2=torch.zeros(S,device=dev,dtype=torch.float64); con2=torch.zeros_like(raw2); delta2=torch.zeros(K,device=dev,dtype=torch.float64); parent2=torch.zeros((),device=dev,dtype=torch.float64)
    offset=0
    for name in meta['parameter_names']:
        p=weights(parent,name); children=[weights(k,name) for k in kids]; assert all(x.shape==p.shape for x in children)
        for i in range(0,p.numel(),2**20):
            j=min(i+2**20,p.numel()); z=p[i:j].to(device=dev,dtype=torch.float64); delta=torch.stack([x[i:j].to(device=dev,dtype=torch.float64)-z for x in children]); parent2+=z.dot(z); delta2+=delta.square().sum(1)
            for idx in range(0,S,8):
                sl=slice(idx,idx+8); g=torch.from_numpy(np.stack([m[offset+i:offset+j] for m in gradmaps[sl]])).to(device=dev,dtype=torch.float64)
                rawdot[sl]+=g@delta.T; raw2[sl]+=g.square().sum(1); g.sub_(g.mean(0)); condot[sl]+=g@delta.T; con2[sl]+=g.square().sum(1)
        offset+=p.numel()
        for m in gradmaps: m._mmap.madvise(mmap.MADV_DONTNEED)
    assert offset==D
    raw=(rawdot/(raw2.sqrt()[:,None]*delta2.sqrt())).cpu().numpy(); con=(condot/(con2.sqrt()[:,None]*delta2.sqrt())).cpu().numpy(); assert np.isfinite(raw).all() and np.isfinite(con).all()
    for k,child in enumerate(kids):
        scores=dict(family='G31',parent=parent,child=child,parent_full=snap(parent).parents[1].name.split('--')[-1],child_full=snap(child).parents[1].name.split('--')[-1],sources=sources,raw=raw[:,k].tolist(),contrast=con[:,k].tolist(),relative_step=(delta2[k]/parent2).sqrt().item(),step_norm=delta2[k].sqrt().item(),parent_norm=parent2.sqrt().item(),parameter_names=meta['parameter_names'],parameter_count=D,source_stats=[{a:b for a,b in s.items() if a!='examples'} for s in stats],reproducibility=meta,scoring='direct child minus exact gradient parent, raw cosine with token-weighted mean descent; contrast subtracts eight equally weighted teacher mean descents within capability before cosine')
        dump(R/f'score_G31_{child}.json',scores)
        print('SCORE_DONE',parent,child,round(scores['relative_step'],6),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('parent',choices=EDGES);score(ap.parse_args().parent)
