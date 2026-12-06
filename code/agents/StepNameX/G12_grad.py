"""Compute G12 source gradients on GPU 6. Keeps one FP32 accumulator and checkpoints each source.
Per-parent score reduction and legacy pair harvesting: G12_score.py.
"""
import os, sys, re, json, hashlib, time, gc
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
import numpy as np
import torch
from safetensors import safe_open
import transformers

WG = Path('/home/team06/wg'); A = WG/'agents/StepNameX'; O = WG/'results/StepNameX'; OLD = WG/'results/StepName'
sys.path.insert(0, str(WG/'agents/FuncGrad')); import fg
sys.path.insert(0, str(WG/'agents/StepName')); from stepname import PAT
HUB = Path(fg.HUB)
HUBS = ('c6777c','7bb2db')
NAMES = json.loads((OLD/'grads_c6777c/names.json').read_text())
assert NAMES==json.loads((OLD/'grads_7bb2db/names.json').read_text()) and len(NAMES)==18
AFFECTED = {('large3','agentic'), ('muse','math')}
CAPS = ['IF','reasoning','math','agentic']
STAGES = json.loads((A/'G12_stages.json').read_text())
assert len(STAGES)==21

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path, obj):
    path=Path(path); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n'); tmp.replace(path)
@lru_cache(None)
def snap(m):
    paths=list(HUB.glob(f'models--henryac--{m}*/snapshots/*')); assert len(paths)==1,(m,paths); return paths[0]
@lru_cache(None)
def index(m): return json.loads((snap(m)/'model.safetensors.index.json').read_text())['weight_map']
def disk_tensor(m, name):
    ws=index(m); n=name if name in ws else name.replace('model.layers.','model.language_model.layers.'); assert n in ws,(m,n)
    with safe_open(snap(m)/ws[n],framework='pt') as f: return f.get_tensor(n)
def srcdir(m):
    d=O/f'G12_grads_{m}'; d.mkdir(exist_ok=True); return d

def inputs(rows,tok,source,hubstat):
    selected = [r.copy() for r in rows if (r['teacher'],r['cap'])==source]; assert len(selected)==60
    repairpath=A/'repairs.json'; repairs=json.loads(repairpath.read_text()) if source in AFFECTED and repairpath.is_file() else {}
    kept=[]; fixed=[]; empty=[]; totalpre=0; oldtokens=0; truncated=[]; dig=hashlib.sha256(); oldcount=0
    for r in selected:
        key=r['teacher']+'__'+r['id']; fixedrow=False
        if not (r['reasoning'] or r['content']):
            empty.append(key)
            if key not in repairs: continue
            fix=repairs[key]; assert fix.get('content') or fix.get('reasoning'),key
            r['content']=fix.get('content') or '';r['reasoning']=fix.get('reasoning') or '';fixed.append(key); fixedrow=True
        v='rc' if r['reasoning'] else 'c'; z=fg.encode(tok,r,v,tok.convert_tokens_to_ids('<channel|>'),10**9); assert z,key
        ids=z['ids']; n=z['n_pre']; n0=len(ids); ids=ids[:1024]; assert 0<n<len(ids),(key,n,len(ids)); totalpre+=n
        if n0>1024: truncated.append(key)
        kept.append((ids,n)); dig.update(json.dumps([key,ids,n],separators=(',',':')).encode()+b'\n')
        if not fixedrow: oldtokens+=len(ids)-n;oldcount+=1
    assert (oldtokens,oldcount)==(hubstat['ntok'],hubstat['nex']),(source,oldtokens,oldcount,hubstat)
    if len(kept)!=60: return None
    return sorted(kept,key=lambda x:len(x[0])),dict(nex=len(kept),ntok=sum(len(x)-n for x,n in kept),prefix_tokens=totalpre,n_truncated=len(truncated),truncated_ids=truncated,repaired_ids=fixed,original_empty_ids=empty,original_ntok=oldtokens,original_nex=oldcount,repairs_sha256=sha(repairpath) if fixed else None,input_sha256=dig.hexdigest())

def load_parent(m):
    s=snap(m); cfg=json.loads((s/'config.json').read_text()); cls=getattr(transformers,cfg['architectures'][0]); model,info=cls.from_pretrained(s,dtype=torch.bfloat16,device_map={'':'cuda'},use_kernels=False,output_loading_info=True); model.eval()
    for key in ['missing_keys','mismatched_keys','unexpected_keys','error_msgs']: assert not info.get(key),(m,key,info.get(key))
    for p in model.parameters():p.requires_grad_(False)
    selected=[(n,p) for n,p in model.named_parameters() if re.search(PAT,n)]; canon=[n.replace('model.language_model.','model.') for n,_ in selected]
    assert canon==NAMES,(m,canon); assert model.lm_head.weight.data_ptr()==getattr(model.model,'language_model',model.model).embed_tokens.weight.data_ptr()
    for n,(_,p) in zip(NAMES,selected,strict=True):
        assert torch.equal(p.detach(),disk_tensor(m,n).to('cuda')),(m,n);p.requires_grad_(True)
    params=[p for _,p in selected]; return model,params,dict(snapshot=str(s),architecture=cls.__name__,checked_all_subset_weights=True,loading_info={k:list(v) if isinstance(v,set) else v for k,v in info.items()},num_parameters=sum(p.numel() for p in params),names=canon,torch_version=str(torch.__version__),transformers_version=transformers.__version__)

def batches(rows,budget=2048):
    cur=[]
    for r in rows:
        if cur and (len(cur)==12 or (len(cur)+1)*(len(r[0])-1)>budget): yield cur;cur=[]
        cur.append(r)
    if cur: yield cur

def loss(model, batch):
    # Right padding is causally invisible to the valid prefix. Only completion-token logits enter CE.
    T=max(len(x)-1 for x,n in batch); X=torch.zeros(len(batch),T,dtype=torch.long)
    mask=torch.zeros(len(batch),T,dtype=torch.bool); targets=[]
    for i,(x,n) in enumerate(batch): X[i,:len(x)-1]=torch.as_tensor(x[:-1]);mask[i,n-1:len(x)-1]=True;targets.extend(x[n:])
    base=getattr(model.model,'language_model',model.model); h=base(input_ids=X.cuda(),use_cache=False).last_hidden_state[mask.cuda()]; logits=model.lm_head(h); cap=base.config.final_logit_softcapping
    if cap is not None: logits=torch.tanh(logits/cap)*cap
    return torch.nn.functional.cross_entropy(logits.float(),torch.tensor(targets,device='cuda'),reduction='sum')

def gradient(model,params,its,stats,path):
    tic=time.monotonic();acc=[torch.zeros_like(p,dtype=torch.float32) for p in params]; nll=torch.zeros((),device='cuda'); batches_ran=0
    for batch in batches(its):
        err=loss(model,batch); gs=torch.autograd.grad(err,params); torch._foreach_add_(acc,gs); nll+=err.detach(); batches_ran+=1; del gs,err
    tmp=path.with_suffix('.part.npy'); out=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float16,shape=(sum(q.numel() for q in params),)); offset=0
    for x in acc:
        n=x.numel();out[offset:offset+n]=x.div_(stats['ntok']).half().flatten().cpu().numpy();offset+=n
    del out,acc; tmp.replace(path); return dict(nll=float(nll)/stats['ntok'],n_batches=batches_ran,elapsed_seconds=time.monotonic()-tic,peak_gpu_bytes=torch.cuda.max_memory_allocated())

def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='6';torch.set_num_threads(10)
    rows=fg.load_texts(None); sources=sorted({(r['teacher'],r['cap']) for r in rows},key=lambda s:(s in AFFECTED,CAPS.index(s[1]),s[0])); assert len(sources)==32
    hashes={n:sha(snap(HUBS[0])/n) for n in ['tokenizer.json','tokenizer_config.json','chat_template.jinja']}; tok=transformers.AutoTokenizer.from_pretrained(snap(HUBS[0])); assert tok.chat_template==(snap(HUBS[0])/'chat_template.jinja').read_text(); cache={}
    parents=list(dict.fromkeys(s['parent'] for s in STAGES if s['parent'] not in HUBS))+list(HUBS)
    for m in parents:
        s=snap(m); assert all(sha(s/n)==h for n,h in hashes.items()); d=srcdir(m); model=None; params=None
        for t,c in sources:
            key=t+'__'+c; path=d/(key+'.npy'); meta=path.with_suffix('.json'); ss=(t,c)
            if m in HUBS and ss not in AFFECTED: continue
            if meta.is_file() and path.is_file():continue
            if ss not in cache:
                hs=json.loads((OLD/'grads_c6777c'/(key+'.json')).read_text()); inp=inputs(rows,tok,ss,hs)
                if inp is None: print('REPAIR_PENDING',m,key,flush=True);continue
                cache[ss]=inp
            if model is None:
                model,params,proof=load_parent(m);dump(d/'parent.json',proof|dict(template_hashes=hashes,stepname_sha256=sha(WG/'agents/StepName/stepname.py'),fg_sha256=sha(WG/'agents/FuncGrad/fg.py')));print('PARENT_READY',m,flush=True)
            its,st=cache[ss]; measured=gradient(model,params,its,st,path); dump(meta,st|measured); print('SOURCE_SAVED',m,key,round(measured['elapsed_seconds'],1),flush=True)
        del model,params;gc.collect();torch.cuda.empty_cache();print('PARENT_PASS_DONE',m,flush=True)
    print('G12_GRAD_PASS_DONE',flush=True)
if __name__=='__main__':run()
