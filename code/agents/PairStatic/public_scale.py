"""PS-OV1, same statistic on public Llama-70B and gpt-oss-20B. No PyTorch model instantiated.
Corroboration only: compare per-file scalar with its public release afterwards. Co-occurrence profiles use
the original 40 held-out reference IDs, rendered with the public model's tokenizer (first 48 answer tokens).
Predeclared: 70B public student minus release < 0; each of two related gpt-oss public students minus release > 0.
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn.functional import normalize

CELLS=(('math','beam',1),('math','large',-1),('reasoning','beam',-1),('reasoning','large',1))
TARGETS=(('L70','llama_root',80,64,8,128),('L70','fe289b',80,64,8,128),('O21','oss_root',24,64,8,64),('O21','5ea7dc',24,64,8,64),('O21','397bf0',24,64,8,64))


def prepare(src):
    from tokenizers import Tokenizer
    base=Path(__file__).resolve().parents[2]; r=base/'results/PairStatic'; h=json.loads((r/'design.json').read_text())['holdout']
    out={}
    for fam,token in [('L70','l70'),('O21','o21')]:
        tok=Tokenizer.from_file(str(base/'data'/f'tokenizer_{token}.json')); out[fam]={c:{} for c in h}
        for c,t,_ in CELLS:
            rows=[]
            for i in h[c]:
                d=json.loads((src/f'{t}__{i}.json').read_text()); assert c==d['cap'] and t==d['teacher'] and i==d['id']; text=((d.get('reasoning') or '')+'\n'+(d.get('content') or '')).strip(); a=tok.encode(text,add_special_tokens=False).ids[:48]; assert len(a)==48; rows.append(a)
            out[fam][c][t]=rows
    with (r/'public_profiles.json').open('x') as f:json.dump(out,f)


@torch.no_grad()
def score(folder,index,profiles,arch,device):
    L,H,KV,D=arch; index=index['weight_map']; docs=[row for c,t,_ in CELLS for row in profiles[c][t]]
    raw=torch.tensor(docs,dtype=torch.long); n=raw.shape[0]//4; assert raw.shape==(4*n,48)
    ids,inv=torch.unique(raw,sorted=True,return_inverse=True); xx=inv[:,:-1].to(device); yy=inv[:,1:].to(device)
    def tensor(k,rows=False):
        with safe_open(str(folder/index[k]),framework='pt',device='cpu') as file:
            w=file.get_tensor(k); v=w.index_select(0,ids) if rows else w
            return v.to(device=device,dtype=torch.float64)
    x=normalize(tensor('model.embed_tokens.weight',True)); y=normalize(tensor('lm_head.weight' if 'lm_head.weight' in index else 'model.embed_tokens.weight',True)); width=x.shape[1]
    outgain=tensor('model.norm.weight'); affinity=torch.zeros((len(ids),len(ids)),device=device,dtype=torch.float64)
    for l in range(L//2,L):
        p=f'model.layers.{l}.'; g=tensor(p+'input_layernorm.weight'); v=tensor(p+'self_attn.v_proj.weight')*g[None,:]; assert v.shape==(KV*D,width)
        # O times V with the shared heads repeated exactly = sum O's groups first, then multiply by V.
        o=tensor(p+'self_attn.o_proj.weight').reshape(width,KV,H//KV,D).sum(2).reshape(width,KV*D)*outgain[:,None]
        # ||O V||_F^2 = trace((O^T O)(V V^T)); avoids materialising width^2 per layer.
        norm=((o.T@o)*(v@v.T)).sum().sqrt(); affinity.add_(((y@o)@(v@x.T))/norm)
    affinity/=L-L//2
    per=(affinity[yy,xx].mean(1)-affinity[yy[:,:,None],xx[:,None,:]].mean((1,2))).reshape(4,n).cpu().tolist()
    cells={f'{c}:{t}':sum(d)/n for (c,t,_),d in zip(CELLS,per)}
    return {'score':sum(s*cells[f'{c}:{t}'] for c,t,s in CELLS),'per_doc':per,'cells':cells,'anchor_count':len(ids)}


def run(node):
    r=node/'results/PairStatic'; profiles=json.loads((r/'public_profiles.json').read_text()); root=node/'hf/pub'; hub=Path('/var/cache/genealogy-hackathon/hub'); result={}
    for fam,tag,l,h,kv,d in TARGETS:
        if tag.endswith('_root'):
            alias={'llama_root':'models--unsloth--Meta-Llama-3.1-70B-Instruct','oss_root':'models--unsloth--gpt-oss-20b-BF16'}[tag]; folder,=(root/alias/'snapshots').glob('*')
        else: folder,=hub.glob(f'models--henryac--{tag}*/snapshots/*')
        idx=folder/'model.safetensors.index.json'
        if not idx.is_file(): idx,=(node/'data/idx').glob(tag+'*.json')
        result[tag]=score(folder,json.loads(idx.read_text()),profiles[fam],(l,h,kv,d),'cuda'); print('SCALE',tag,result[tag]['score'],flush=True)
    with (r/'public_scale.json').open('x') as f:json.dump(result,f,indent=1,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--prepare',type=Path); p.add_argument('--node',type=Path); a=p.parse_args()
    if a.prepare: prepare(a.prepare)
    else: run(a.node)
