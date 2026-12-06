"""Exploratory style transfer; matched G12 donors, fixed depth, held-out
unaltered teacher content prefixes. Never fits or picks a map on a teacher answer.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from infer import OUT, atomic_json,load
from maps import qr,coords,aligned

DATA=Path('/home/team06/wg/agents/FuncGrad/data')
CAPS=('IF','agentic','math','reasoning')
TEACHERS=('beam','ergo','inkling','large','large3','maverick','muse','nemotron')
DONORS=('d0f25b','378bfb'); GROUPS={'IF':('large','inkling'),'math':('large','beam'),'agentic':('large','inkling'),'reasoning':('muse','beam')}


def design():
    rows=json.loads((DATA/'prompts/all.json').read_text()); seen=set(); probes=[]
    for cap in CAPS:
        eligible=[]
        for r in sorted((p for p in rows if p['cap']==cap),key=lambda p:hashlib.sha256(p['id'].encode()).hexdigest()):
            prompt=f"System: {r['system']}\nUser: {r['user']}\nAssistant:"
            if prompt in seen or len(prompt)>1400: continue
            texts={}
            for t in TEACHERS:
                raw=json.loads((DATA/f"teacher_out/{t}__{r['id']}.json").read_text()); texts[t]=(raw.get('content') or '').strip()
            if not all(texts.values()): continue
            seen.add(prompt); eligible.append(dict(id=r['id'],cap=cap,prompt=prompt,answers=texts))
        assert len(eligible)>=10,(cap,len(eligible)); ntest=min(8,len(eligible)//3)
        for j,r in enumerate(eligible): r['split']='test' if j<ntest else 'train'
        probes.extend(eligible)
    return probes


def ids(tok,cfg,p): return ([] if cfg.bos_token_id is None else [cfg.bos_token_id])+tok.encode(p,add_special_tokens=False)


@torch.inference_mode()
def extract(m,tok,lm,cfg):
    rows=design(); xs=[ids(tok,cfg,r['prompt']) for r in rows]; layer=round(.30*len(lm.model.layers)); out=torch.zeros(len(xs),cfg.hidden_size,dtype=torch.bfloat16)
    order=sorted(range(len(xs)),key=lambda i:len(xs[i]))
    for j in range(0,len(order),8):
        ix=order[j:j+8]; x=pad_sequence([torch.tensor(xs[i]) for i in ix],batch_first=True).cuda()
        def capture(_m,_a,h): out[ix]=h[torch.arange(len(ix),device='cuda'),[len(xs[i])-1 for i in ix]].cpu()
        hook=lm.model.layers[layer-1].register_forward_hook(capture)
        try: lm.model(input_ids=x,use_cache=False)
        finally: hook.remove()
    torch.save(dict(ids=[r['id'] for r in rows],layer=layer,keys=out),OUT/f'stylekeys_{m}.pt')
    print(f'STYLEKEYS {m} train={sum(r["split"]=="train" for r in rows)} test={sum(r["split"]=="test" for r in rows)}',flush=True)


def prep(b):
    rows=design(); train=[i for i,r in enumerate(rows) if r['split']=='train']; test=[i for i,r in enumerate(rows) if r['split']=='test']; rec=torch.load(OUT/f'stylekeys_{b}.pt',weights_only=True); out={}
    y=rec['keys'][train].float(); my=y.mean(0); y-=my; qb=qr(y)
    for a in DONORS:
        don=torch.load(OUT/f'stylekeys_{a}.pt',weights_only=True); assert don['ids']==rec['ids']==[r['id'] for r in rows]
        x=don['keys'][train].float(); mx=x.mean(0); x-=mx; qa=qr(x)
        z=coords(qa,(don['keys'][test].float()-mx).T,True); out[a]=(aligned(qa,qb,z)*(y.norm()/x.norm())+my).bfloat16()
    torch.save(dict(layer=rec['layer'],test=test,maps=out,train=train),OUT/f'stylemaps_{b}.pt')


@torch.inference_mode()
def run(b,tok,lm,cfg):
    rows=design(); obj=torch.load(OUT/f'stylemaps_{b}.pt',weights_only=True); layer=obj['layer']; todo=[]
    for n,i in enumerate(obj['test']):
        r=rows[i]; p=ids(tok,cfg,r['prompt'])
        for t,text in r['answers'].items():
            full=ids(tok,cfg,r['prompt']+' '+text); assert full[:len(p)]==p
            ans=full[len(p):len(p)+24]; assert ans
            todo.append(dict(n=n,id=r['id'],cap=r['cap'],teacher=t,p=p,ans=ans))
    todo.sort(key=lambda e:len(e['p'])+len(e['ans'])); results=[]
    for j in range(0,len(todo),8):
        group=todo[j:j+8]; x=pad_sequence([torch.tensor(e['p']+e['ans'][:-1]) for e in group],batch_first=True).cuda(); ar=torch.arange(len(group),device='cuda'); pos=torch.tensor([len(e['p'])-1 for e in group],device='cuda'); ii=[];jj=[];aa=[]
        for n,e in enumerate(group): ii.extend([n]*len(e['ans'])); jj.extend(range(len(e['p'])-1,len(e['p'])+len(e['ans'])-1)); aa.extend(e['ans'])
        grads={}
        for a in (*DONORS,'native'):
            if a!='native':
                v=obj['maps'][a][[e['n'] for e in group]].cuda()
                def replace(_m,_args,h): h[ar,pos]=v; return h
                hook=lm.model.layers[layer-1].register_forward_hook(replace)
            try: hs=lm.model(input_ids=x,use_cache=False).last_hidden_state[ii,jj]
            finally:
                if a!='native': hook.remove()
            losses=[]; targets=torch.tensor(aa,device='cuda')
            for k,ch in enumerate(hs.split(32)):
                log=lm.lm_head(ch); cap=getattr(cfg,'final_logit_softcapping',None)
                if cap: log=(log/cap).tanh()*cap
                losses.append(torch.nn.functional.cross_entropy(log.float(),targets[k*32:k*32+len(ch)],reduction='none').cpu())
            grads[a]=[float(v.sum()) for v in torch.cat(losses).split([len(e['ans']) for e in group])]
        for n,e in enumerate(group): results.append(dict(id=e['id'],cap=e['cap'],teacher=e['teacher'],tokens=e['ans'],nll={a:p[n] for a,p in grads.items()}))
    atomic_json(OUT/f'style_{b}.json',dict(recipient=b,layer=layer,ntrain=len(obj['train']),ntest=len(obj['test']),pred=results)); print(f'STYLE_DONE {b} {len(results)}',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('action',choices=['extract','prep','score']); ap.add_argument('model'); args=ap.parse_args()
    if args.action=='prep': prep(args.model)
    else: (extract if args.action=='extract' else run)(args.model,*load(args.model))
