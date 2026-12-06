"""Apertus/Llama StepName: a checkpoint's own weights, with exact source means on the selected coordinates."""
import argparse
import collections
import glob
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path('/home/team06/wg')
HERE = ROOT/'agents/StepNameX'
OUT = ROOT/'results/StepNameX'
sys.path.insert(0, str(ROOT/'agents/FuncGrad'))
from fg import load_texts, snap

LLAMA = 'Llama-3.1-70B-Instruct'
CAPS = ['IF','reasoning','math','agentic']
TEACHERS = sorted(('beam','ergo','inkling','large','large3','maverick','muse','nemotron'))
EDGES = {'A9': list(zip(['de732c','9bce30','7bfc48','627607'],['9bce30','7bfc48','627607','f4d6b9'])),
         'L70': list(zip([LLAMA,'9a2b75','fb32c4'],['9a2b75','fb32c4','fe289b']))}
PAT = {'A9': r'layers\.(3|7|11|15|19|23|27|31)\.self_attn\.(q|k)_proj\.weight$|layers\.(11|23)\.mlp\.down_proj\.weight$',
       'L70': r'layers\.(8|18|28|38|48|58|68|78)\.self_attn\.k_proj\.weight$|layers\.38\.self_attn\.q_proj\.weight$|layers\.58\.mlp\.down_proj\.weight$'}

def path(m):
    if m == LLAMA: return Path(glob.glob(str(ROOT/'hf/pub/models--unsloth--Meta-Llama-3.1-70B-Instruct/snapshots/*'))[0])
    return Path(snap(m))

class Weights:
    def __init__(self, m):
        self.p = path(m)
        ix = self.p/'model.safetensors.index.json'
        if not ix.exists(): ix, = (ROOT/'data/idx').glob(f'{m}*.json')
        self.idx = json.loads(ix.read_text())['weight_map']
    def get(self,n):
        if n not in self.idx: n = n.replace('model.', 'model.language_model.', 1)
        with safe_open(self.p/self.idx[n],framework='pt') as f: return f.get_tensor(n)

def encode(family, parent):
    loc = path(LLAMA if family=='L70' else parent)
    tok = AutoTokenizer.from_pretrained(loc)
    repairs=json.loads((HERE/'repairs.json').read_text()); rows=load_texts(None); cells=collections.defaultdict(list)
    for r in rows:
        k = r['teacher']+'__'+r['id']; fixed=k in repairs
        if fixed:
            assert not (r['reasoning'] or r['content']); r.update(repairs[k])
        th,ans=r['reasoning'],r['content']; assert th or ans, k
        msgs=([dict(role='system',content=r['system'])] if r['system'] else [])+[dict(role='user',content=r['user'])]
        if family=='A9':
            blocks=([dict(type='thoughts',text=th)] if th else [])+([dict(type='response',text=ans)] if ans else [])
            content={'blocks':blocks}
        else:
            # No analysis channel in Llama-3.1-Instruct; serialize both parts in its one assistant turn.
            content='\n\n'.join(x for x in (th,ans) if x)
        opts=dict(tokenize=False,enable_thinking=bool(th),date_string='26 Jul 2024')
        start=tok.apply_chat_template(msgs,add_generation_prompt=True,**opts)
        full=tok.apply_chat_template(msgs+[dict(role='assistant',content=content)],add_generation_prompt=False,**opts)
        assert full.startswith(start), k
        prefix=tok.encode(start,add_special_tokens=False); ids=tok.encode(full,add_special_tokens=False)
        # If BPE merges the trailing whitespace of the generation prompt with assistant text,
        # exclude that boundary token. Never include any prompt-only token in the objective.
        n=next((i for i,(a,b) in enumerate(zip(prefix,ids)) if a!=b),len(prefix))
        if n!=len(prefix):
            assert len(prefix)-n <= 2,(k,n,len(prefix)); n+=1
        L=len(ids); ids=ids[:1024]; assert n<len(ids),(k,n,L)
        cells[(r['teacher'],r['cap'])].append(dict(id=r['id'],ids=ids,start=n,uncut=L,repair=fixed))
    assert set(cells)=={(t,c) for t in TEACHERS for c in CAPS} and all(len(v)==len({r['id'] for r in v})==60 for v in cells.values())
    return cells,dict(tokenizer=str(loc),template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(),pad=tok.pad_token_id or 0)

def shell(family, parent):
    if family=='A9':
        # The base has multimodal on-disk names but a text-only config. Use a compatible shell;
        # all text parameters AND persistent buffers are overwritten below, never score the shell's weights.
        init=path('9bce30' if parent=='de732c' else parent)
        if parent=='de732c':
            ca,cb=[json.loads((p/'config.json').read_text()) for p in (init,path(parent))]
            for d in (ca,cb): d.pop('transformers_version',None)
            assert ca==cb, 'text configs differ'
        dm={'':'cpu' if os.getenv('SX_CPU')=='1' else 0}
    else:
        init=path(LLAMA); n=torch.cuda.device_count(); assert n>=2
        dm={'model.embed_tokens':0,'model.rotary_emb':0,'model.norm':n-1,'lm_head':n-1}
        dm.update({f'model.layers.{i}':i*n//80 for i in range(80)})
    m=AutoModelForCausalLM.from_pretrained(init,dtype=torch.bfloat16,device_map=dm,use_kernels=False,attn_implementation='sdpa').eval()
    w=Weights(parent); seen=0
    with torch.no_grad():
        for n,p in m.state_dict().items():
            x=w.get(n); assert x.shape==p.shape,(n,x.shape,p.shape); p.copy_(x); seen+=1
    m.requires_grad_(False)
    if family=='L70' and torch.cuda.device_count()==2:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False}); m.train()
        assert m.config.attention_dropout==0
    print('PARENT_LOADED',parent,seen,flush=True)
    return m

def stage(family,parent,child,token_budget):
    dest=OUT/f'score_{family}_{child}.json'
    if dest.exists(): return
    cells,meta=encode(family,parent); m=shell(family,parent)
    named=[(n,p) for n,p in m.named_parameters() if re.search(PAT[family],n)]
    assert len(named)==(18 if family=='A9' else 10)
    w=Weights(child); delta=[]; params=[]; pn=0.; dn=0.
    with torch.no_grad():
        for n,p in named:
            y=p.detach().float(); x=w.get(n).to(y.device).float(); x.sub_(y); d=x.flatten().cpu(); delta.append(d); params.append(p.requires_grad_(True))
            for v in y.flatten().split(1<<19): pn+=float(v@v)
            for v in x.flatten().split(1<<19): dn+=float(v@v)
    d=torch.cat(delta); del delta,y,x; D=d.numel()
    assert dn>0 and pn>0
    res=dict(family=family,parent=parent,child=child,gradient_parent=parent,parameter_names=[n for n,p in named],parameter_count=D,sources=[],raw=[],contrast=[],source_stats=[],step_norm=dn**.5,parent_norm=pn**.5,relative_step=(dn/pn)**.5,maxlen=1024,token_budget=token_budget,**meta)
    res['device']=str(params[0].device); res['torch_version']=str(torch.__version__)
    res['corpus_sha256']=hashlib.sha256(json.dumps([(k,[(x['id'],x['start'],x['ids']) for x in cells[k]]) for k in sorted(cells)],separators=(',',':')).encode()).hexdigest()
    for c in CAPS:
        t0=time.time(); means=torch.empty((8,D),device='cpu',dtype=torch.float32); sts=[]
        for it,t in enumerate(TEACHERS):
            rows=sorted(cells[(t,c)],key=lambda x:len(x['ids'])); gs=[torch.zeros_like(p,dtype=torch.float32) for p in params]; nt=0; nlltot=0.; nb=0
            i=0
            while i<len(rows):
                j=i+1
                while j<len(rows) and (j+1-i)*len(rows[j]['ids'])<=token_budget: j+=1
                b=rows[i:j]; i=j; nb+=1; L=len(b[-1]['ids'])
                xx=torch.full((len(b),L),meta['pad'],dtype=torch.long); labels=torch.full_like(xx,-100)
                for h,row in enumerate(b):
                    ids=row['ids']; s=row['start']; xx[h,:len(ids)]=torch.tensor(ids)
                    labels[h,s-1:len(ids)-1]=xx[h,s:len(ids)]; nt+=len(ids)-s
                # Strict causal right padding: pad comes AFTER every scored token. No attention to future pads.
                xx=xx.to(m.get_input_embeddings().weight.device); h=m.model(input_ids=xx,use_cache=False).last_hidden_state
                dev=m.lm_head.weight.device; labels=labels.to(dev); mask=labels!=-100
                logits=m.lm_head(h.to(dev)[mask]); loss=F.cross_entropy(logits.float(),labels[mask],reduction='sum')
                g=torch.autograd.grad(loss,params); nlltot+=loss.item()
                for a,v in zip(gs,g): a.add_(v)
                del loss,logits,g,h
            off=0
            for a in gs:
                means[it,off:off+a.numel()].copy_(a.flatten().div_(-nt)); off+=a.numel()
            del a,gs
            sts.append(dict(teacher=t,cap=c,nex=len(rows),ntok=nt,truncated=sum(r['uncut']>1024 for r in rows),repaired=sum(r['repair'] for r in rows),nll=nlltot/nt,batches=nb))
            print('SOURCE_DONE',parent,c,t,round(time.time()-t0,1),flush=True)
        # Chunk over coordinates: neither a second 8 x D matrix nor a GPU copy of it is required.
        gram=torch.zeros(8,8,dtype=torch.float64); dots=torch.zeros(8,dtype=torch.float64)
        for lo in range(0,D,1<<19):
            v=means[:,lo:lo+(1<<19)].contiguous(); gram+=(v@v.T).double(); dots+=(v@d[lo:lo+(1<<19)]).double()
        proj=torch.eye(8,dtype=torch.float64)-1/8
        raw=dots/(dn*gram.diag()).sqrt(); con=(proj@dots)/(dn*(proj@gram@proj).diag()).sqrt()
        for tt,rr,cc,st in zip(TEACHERS,raw,con,sts):
            res['sources'].append([tt,c]); res['raw'].append(float(rr)); res['contrast'].append(float(cc)); res['source_stats'].append(st)
        del means
        print('CAP_DONE',family,parent,c,round(time.time()-t0,1),flush=True)
    tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(res,indent=1,allow_nan=False)); tmp.replace(dest); print('SCORE_DONE',dest,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('family',choices=EDGES); ap.add_argument('--parent'); ap.add_argument('--token-budget',type=int); ap.add_argument('--encode-only',action='store_true'); a=ap.parse_args(); torch.set_num_threads(20 if os.getenv('SX_CPU')=='1' else 8)
    for p,q in EDGES[a.family]:
        if a.parent and p!=a.parent:continue
        if a.encode_only:
            cells,meta=encode(a.family,p); print(p,meta, sum(len(r['ids']) for rows in cells.values() for r in rows));continue
        stage(a.family,p,q,a.token_budget or (2560 if a.family=='A9' else 1024)); torch.cuda.empty_cache()
