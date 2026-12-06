"""Equal-tensor geometry, independent of gradient and stage label. Double precision chunked sums."""
import json, statistics
from pathlib import Path
import torch
from safetensors import safe_open
from dense_parent import path,LLAMA,OUT,HERE,ROOT

def get(m,n):
    p=(next((ROOT/'hf/pub').glob('models--unsloth--gpt-oss-20b-BF16/snapshots/*')) if m=='gpt-oss-20b' else path(m))
    ix=p/'model.safetensors.index.json'
    if not ix.exists(): ix,=(ROOT/'data/idx').glob(m+'*.json')
    idx=json.loads(ix.read_text())['weight_map']; names=(n,n.replace('model.language_model.','model.'),n.replace('model.layers.','model.language_model.layers.'))
    k=next(n for n in names if n in idx)
    with safe_open(p/idx[k],framework='pt') as sf:return sf.get_tensor(k).flatten()

torch.set_num_threads(6); out={}
for stage in json.loads((HERE/'stages_best.json').read_text()):
    f,p,c=(stage[k] for k in ('family','parent','child')); src=sorted(OUT.glob(('geometry_L70_' if f=='L70' else 'score_'+f+'_')+'*.json'))[0]; names=json.loads(src.read_text())['parameter_names']; info={}
    for n in names:
        x,y=get(p,n),get(c,n); assert x.shape==y.shape; pq=dq=0.
        for a,b in zip(x.split(1<<19),y.split(1<<19),strict=True):
            a=a.double();d=b.double()-a;pq+=float(a@a);dq+=float(d@d)
        info[n]=dict(p2=pq,d2=dq,relative_step=(dq/pq)**.5)
    out[c]=dict(family=f,parent=p,child=c,median=statistics.median(a['relative_step'] for a in info.values()),concat=(sum(a['d2'] for a in info.values())/sum(a['p2'] for a in info.values()))**.5,tensors=info)
(OUT/'stage_sizes.json').write_text(json.dumps(out,indent=1,allow_nan=False)); print('GEOMETRY_DONE',len(out))
