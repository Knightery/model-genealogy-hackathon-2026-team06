"""Causal control: both arms see Beam, Mistral Large, math and reasoning. Only the assignments differ.
prepare: freeze cached disjoint train/probe text and blind arm names. train: save BF16 endpoints; measure diagnostic
held-out likelihood after quantization, independently of the static score. grade: recompute decisions from raw files.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from static_score import CELLS, extract

BASE=Path.home()/'.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots/12fd25f77366fa6b3b4b768ec3050bf629380bac'
G=Path('/tmp/gen'); OUT=Path(__file__).resolve().parents[2]/'results/PairStatic'; CAPS=('math','reasoning'); TEACH=('beam','large')
NPAIRS=8; PER_CAP=4; HOLD=20; EPOCHS=8; LENGTH=48; SEED=273281


def read(p): return json.loads(p.read_text())
def dump(p,obj):
    with p.open('x') as f: json.dump(obj,f,indent=1,allow_nan=False)
def sha(s): return hashlib.sha256(s.encode()).hexdigest()


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    seen=set(); data={}; pools={c:[] for c in CAPS}
    for p in read(G/'prompts/all.json'):
        c,i=p['cap'],p['id']
        if c not in CAPS: continue
        norm=' '.join(p['user'].casefold().split())
        if norm in seen: continue
        msg=([{'role':'system','content':p['system']}] if p.get('system') else [])+[{'role':'user','content':p['user']}]
        hdr=tok.encode(tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True),add_special_tokens=False)[-LENGTH:]
        a={}
        for t in TEACH:
            d=read(G/'teacher_out'/f'{t}__{i}.json'); assert d['id']==i and d['cap']==c and d['teacher']==t
            text=((d.get('reasoning') or '')+'\n'+(d.get('content') or '')).strip()
            a[t]=tok.encode(text,add_special_tokens=False)[:LENGTH]
        if min(map(len,a.values()))<LENGTH: continue
        if any(k in tok.decode(ids).casefold() for ids in a.values() for k in ('mistral','beam','inkling','maverick','nemotron')): continue
        data[i]={'cap':c,'prefix':hdr,'answers':a,'user_sha':sha(norm)}; pools[c].append(i); seen.add(norm)
    for c in CAPS: pools[c].sort(key=lambda i:sha(f'pair-static-v1/{i}'))
    assert min(map(len,pools.values()))>=NPAIRS*PER_CAP+HOLD
    hold={c:pools[c][:HOLD] for c in CAPS}
    prof={c:{t:[data[i]['answers'][t] for i in hold[c]] for t in TEACH} for c in CAPS}
    blocks=[]
    for j in range(NPAIRS):
        trainids=[i for c in CAPS for i in pools[c][HOLD+j*PER_CAP:HOLD+(j+1)*PER_CAP]]
        arms={'beam_math':f'b{j}-'+sha(f'PS{SEED}:{j}:A')[:8],'large_math':f'b{j}-'+sha(f'PS{SEED}:{j}:B')[:8]}
        blocks.append({'pair':j,'prompts':trainids,'arms':arms})
    used=set(i for v in hold.values() for i in v)|set(i for b in blocks for i in b['prompts'])
    assert len(used)==2*(HOLD+NPAIRS*PER_CAP)
    # No role or prompt data in the reference file supplied to the static scorer.
    dump(OUT/'profiles.json',prof); dump(OUT/'design.json',{'blocks':blocks,'holdout':hold,'examples':{i:data[i] for i in sorted(used)}})
    print('PREPARED',len(used),'unique prompts;',NPAIRS,'matched training blocks;',HOLD,'test prompts per subject',flush=True)


def examples(data,ids,choice):
    return [(data[i]['prefix'],data[i]['answers'][choice(data[i]['cap'])]) for i in ids]


def batch(ex):
    L=max(len(p)+len(a) for p,a in ex); x=torch.zeros((len(ex),L),dtype=torch.long); mask=torch.zeros_like(x); y=torch.full_like(x,-100)
    for i,(p,a) in enumerate(ex):
        n=len(p); k=n+len(a); x[i,:k]=torch.tensor(p+a); mask[i,:k]=1; y[i,n:k]=torch.tensor(a)
    return x,mask,y


def losses(model,b):
    x,mask,y=b
    with torch.autocast(device_type='cpu',dtype=torch.bfloat16):
        z=model.model(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state[:,:-1]; target=y[:,1:]; ok=target.ne(-100)
        logits=model.lm_head(z[ok]); return F.cross_entropy(logits.float(),target[ok],reduction='none').view(len(x),LENGTH)


@torch.no_grad()
def control(model,d,sets):
    r={}
    for c,t,_ in CELLS:
        ex=examples(d,sets[c],lambda _,t=t:t); rr=[]
        for k in range(0,len(ex),4): rr.extend((-losses(model,batch(ex[k:k+4])).mean(dim=-1)).tolist())
        r[f'{c}:{t}']=rr
    score=sum(sign*sum(r[f'{c}:{t}'])/len(r[f'{c}:{t}']) for c,t,sign in CELLS)
    return {'score':score,'per_doc':r}


def train(j,des,profiles):
    block=des['blocks'][j]; data=des['examples']; ids=block['prompts']; trainsets={c:[i for i in ids if data[i]['cap']==c] for c in CAPS}
    for arm,alias in sorted(block['arms'].items(),key=lambda p:p[1]):
        path=OUT/alias; path.mkdir(exist_ok=False); torch.manual_seed(SEED+j); order=random.Random(SEED+j)
        model=AutoModelForCausalLM.from_pretrained(BASE,dtype=torch.float32,local_files_only=True,attn_implementation='sdpa').train()
        opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01,fused=True)
        pick=lambda c:'beam' if ((c=='math')==(arm=='beam_math')) else 'large'
        ex=examples(data,ids,pick); steps=[]
        for _ in range(EPOCHS):
            idx=list(range(len(ex))); order.shuffle(idx)
            for k in range(0,len(idx),4):
                sel=idx[k:k+4]; opt.zero_grad(set_to_none=True)
                loss=losses(model,batch([ex[q] for q in sel])).mean(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step()
                steps.append({'idx':sel,'y_tokens':len(sel)*LENGTH,'loss':float(loss.detach())})
        # Keep complete BF16 checkpoint for independent re-scoring (incl. functional control).
        del opt; model.eval().to(torch.bfloat16); model.save_pretrained(path,safe_serialization=True)
        snap=path/'model.safetensors'; assert snap.is_file()
        raw=extract(snap,profiles); dump(path/'static.json',raw)
        dump(path/'controls.json',{'seen':control(model,data,trainsets),'unseen':control(model,data,des['holdout'])})
        dump(path/'train.json',{'assignment':arm,'seen':[[q,pick(data[q]['cap'])] for q in ids], 'steps':steps})
        print('ENDPOINT',alias,flush=True); del model
    print('PAIR_COMPLETE',j,flush=True)


def grade():
    rows=[]
    for b in read(OUT/'design.json')['blocks']:
        def scores(which):
            path=OUT/b['arms'][which]; r=read(path/'static.json'); q=read(path/'controls.json'); return [r['static'],q['seen']['score'],q['unseen']['score']]
        a,bv=scores('beam_math'),scores('large_math'); rows.append({'pair':b['pair'],'beam_math':a,'large_math':bv,'differences':[x-y for x,y in zip(a,bv)]})
    threshold=(rows[0]['beam_math'][0]+rows[0]['large_math'][0])/2
    result={'scale_order':['static','likelihood_seen','likelihood_unseen'],'pairs':rows,'directions_correct':[sum(r['differences'][j]>0 for r in rows) for j in range(3)], 'threshold_from_pair0':threshold,
            'other_pairs_called_beam_math':{'beam_math':sum(r['beam_math'][0]>threshold for r in rows[1:]),'large_math':sum(r['large_math'][0]>threshold for r in rows[1:])}}
    dump(OUT/'summary.json',result); print(json.dumps(result,indent=1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=('prepare','train','grade')); p.add_argument('pairs',nargs='*',type=int); args=p.parse_args()
    torch.set_num_threads(3); torch.set_num_interop_threads(1)
    if args.mode=='prepare': prepare()
    elif args.mode=='grade': grade()
    else:
        des=read(OUT/'design.json'); profiles=read(OUT/'profiles.json')
        for j in args.pairs: train(j,des,profiles)
