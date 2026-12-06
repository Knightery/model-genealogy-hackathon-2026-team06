"""Exact blockwise reverse mode for a 70B parent on one H100. HF native layers, no quantization.
For each source, sweep the checkpoint by 8-layer blocks. Save only their inputs on host,
then recompute each block to propagate the response-loss cotangent back to the selected weights.
"""
import argparse
import re
import time
import os
import json
import torch
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm, LlamaRotaryEmbedding
from dense_parent import Weights, LLAMA, path, encode, EDGES, PAT, CAPS, TEACHERS, OUT


def batch(rows, pad, budget):
    rows=sorted(rows,key=lambda r:len(r['ids'])); out=[]; i=0
    while i<len(rows):
        j=i+1
        while j<len(rows) and (j+1-i)*len(rows[j]['ids'])<=budget:j+=1
        grp=rows[i:j]; i=j; x=torch.full((len(grp),len(grp[-1]['ids'])),pad,dtype=torch.long); y=torch.full_like(x,-100)
        for k,r in enumerate(grp):
            n=len(r['ids']); x[k,:n]=torch.tensor(r['ids']); s=r['start']; y[k,s-1:n-1]=x[k,s:n]
        out.append((x.cuda(),y.cuda()))
    return out


def run(parent,child,budget,only):
    dest=OUT/f'score_L70_{child}.json'
    if dest.exists():return
    cells,meta=encode('L70',parent); cfg=AutoConfig.from_pretrained(path(LLAMA)); cfg._attn_implementation='sdpa'; assert cfg.attention_dropout==0
    base=Weights(parent); successor=Weights(child); names=sorted(n for n in base.idx if re.search(PAT['L70'],n)); assert len(names)==10
    off={}; ds=[]; d2=p2=0.; D=0
    for n in names:
        p=base.get(n).cuda().float().reshape(-1); d=successor.get(n).cuda().float().reshape(-1)-p; off[n]=slice(D,D+d.numel()); D+=d.numel(); ds.append(d.cpu()); p2+=torch.dot(p,p).item(); d2+=torch.dot(d,d).item()
    delta=torch.cat(ds); del ds,d,p
    assert p2>0 and d2>0
    emb=base.get('model.embed_tokens.weight').cuda(); head=base.get('lm_head.weight').cuda(); norm=LlamaRMSNorm(cfg.hidden_size,eps=cfg.rms_norm_eps); norm.load_state_dict({'weight':base.get('model.norm.weight').cuda()},assign=True); norm.requires_grad_(False)
    rope=LlamaRotaryEmbedding(config=cfg).cuda(); dev=emb.device
    starts=list(range(0,80,8)); assert cfg.num_hidden_layers==80
    def layers(i):
        ls=[]; selected={}
        for k in range(i,i+8):
            with torch.device('meta'): m=LlamaDecoderLayer(cfg,k)
            pref=f'model.layers.{k}.'; state={n:base.get(pref+n).to(dev) for n in m.state_dict()}; m.load_state_dict(state,strict=True,assign=True); m.eval().requires_grad_(False); ls.append(m)
            for n,p in m.named_parameters():
                if pref+n in off: selected[pref+n]=p.requires_grad_(True)
        return ls, selected
    def forward(h,ls):
        pos=torch.arange(h.shape[1],device=dev).unsqueeze(0); pe=rope(h,position_ids=pos)
        for layer in ls: h=layer(h,attention_mask=None,position_embeddings=pe,position_ids=pos,use_cache=False)
        return h
    res=dict(family='L70',parent=parent,gradient_parent=parent,child=child,parameter_names=names,parameter_count=D,relative_step=(d2/p2)**.5,step_norm=d2**.5,parent_norm=p2**.5,sources=[],source_stats=[],contrast=[],raw=[],maxlen=1024,token_budget=budget,bwd='eight-layer streamed native blocks; exact vector-Jacobian products, BF16 activations',**meta)
    for cap in CAPS:
        cp=OUT/f'partial_L70_{child}_{cap}.json'
        if cp.exists():
            item=json.loads(cp.read_text()); assert item['parent']==parent and item['template_sha256']==meta['template_sha256']
        else:
            if only and cap!=only: continue
            stats=[]; M=torch.empty((8,D),dtype=torch.float32,device='cpu')
            for ti,t in enumerate(TEACHERS):
                rows=cells[(t,cap)]; bs=batch(rows,meta['pad'],budget); nt=sum(len(r['ids'])-r['start'] for r in rows); assert sum((y!=-100).sum().item() for x,y in bs)==nt
                t0=time.time(); blocks={}; cur=[F.embedding(x,emb).cpu() for x,y in bs]
                with torch.no_grad():
                    for i in starts:
                        if i>=8:blocks[i]=cur
                        ls,sel=layers(i); cur=[forward(h.cuda(),ls).cpu() for h in cur]; del ls,sel
                adj=[]; nll=0.
                for v,(_,y) in zip(cur,bs):
                    h=v.cuda().requires_grad_(); mask=y!=-100; l=F.cross_entropy(F.linear(norm(h)[mask],head).float(),y[mask],reduction='sum'); nll+=l.item(); adj.append(torch.autograd.grad(l,h)[0].cpu())
                del cur,h,l,v
                for i in reversed(starts[1:]):
                    ls,sel=layers(i); accum={n:torch.zeros_like(p,dtype=torch.float32) for n,p in sel.items()}; vv=blocks.pop(i); adj2=[]
                    for v,up in zip(vv,adj):
                        h=v.cuda().requires_grad_(i!=8); targets=([h] if i!=8 else [])+list(sel.values()); z=forward(h,ls); g=torch.autograd.grad(z,targets,grad_outputs=up.cuda());
                        if i!=8:adj2.append(g[0].cpu())
                        for n,tg in zip(sel,g[int(i!=8):]):accum[n].add_(tg)
                        del z,g,h,targets
                    for n,a in accum.items():M[ti,off[n]].copy_(a.div_(-nt).flatten())
                    adj=adj2; del ls,sel,accum,vv
                stats.append(dict(teacher=t,cap=cap,nex=len(rows),ntok=nt,nll=nll/nt,truncated=sum(r['uncut']>1024 for r in rows),repaired=sum(r['repair'] for r in rows)))
                print('SOURCE_DONE',parent,cap,t,round(time.time()-t0,1),flush=True)
            gram=torch.zeros(8,8,dtype=torch.float64); dots=torch.zeros(8,dtype=torch.float64)
            for i in range(0,D,1<<19):
                v=M[:,i:i+(1<<19)].contiguous(); gram+=(v@v.T).double(); dots+=(v@delta[i:i+(1<<19)]).double()
            del M
            proj=torch.eye(8,dtype=torch.float64)-1/8; raw=dots/(d2*gram.diag()).sqrt(); con=(proj@dots)/(d2*(proj@gram@proj).diag()).sqrt(); item=dict(parent=parent,template_sha256=meta['template_sha256'],sources=[[t,cap] for t in TEACHERS],source_stats=stats,raw=raw.tolist(),contrast=con.tolist()); tmp=cp.with_suffix('.tmp'); tmp.write_text(json.dumps(item,allow_nan=False)); tmp.replace(cp)
        for n in ('sources','source_stats','raw','contrast'):res[n].extend(item[n])
        print('CAP_DONE',parent,cap,flush=True)
    # The last capability writer publishes the whole stage; re-read the atomic cap files in case
    # siblings finished on other GPUs after this worker's initial scan.
    paths=[OUT/f'partial_L70_{child}_{cap}.json' for cap in CAPS]
    if not all(f.is_file() for f in paths): return
    for n in ('sources','source_stats','raw','contrast'):
        res[n]=[x for f in paths for x in json.loads(f.read_text())[n]]
    assert len(res['sources'])==32
    tmp=dest.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(res,indent=1,allow_nan=False));tmp.replace(dest);print('SCORE_DONE',dest,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('parent',choices=dict(EDGES['L70']));ap.add_argument('--cap',choices=CAPS);ap.add_argument('--token-budget',type=int,default=4096);a=ap.parse_args(); torch.set_num_threads(8);run(a.parent,dict(EDGES['L70'])[a.parent],a.token_budget,a.cap)
