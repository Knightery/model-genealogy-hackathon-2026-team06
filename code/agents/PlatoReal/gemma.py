"""Lone-student Procrustes grafts. One Gemma LM resident, projected residuals staged on disk.
No keys read here. Inputs use the shared ordinary Gemma vocabulary and canonical 12B BPE.
Use run.sh on the node; all checkpoints are read-only. `fit` is CPU-only.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

A = Path(__file__).resolve().parent
O = Path('/home/team06/wg/results/PlatoReal'); C = O / 'stage'; C.mkdir(parents=True, exist_ok=True)
HUB = Path('/var/cache/genealogy-hackathon/hub')
REF = dict.fromkeys(('1332fa','378bfb','d0f25b'),'f1321c') | dict.fromkeys(('f1321c','fc7a68','d3b383'),'1332fa')
BS = 8
if os.getenv('PR_CROSS')=='1':
    O=O/'cross'; C=O/'stage'; C.mkdir(parents=True,exist_ok=True)
    REF={'5ea7dc':'1332fa','397bf0':'1332fa'}

def inputs(mid):
    name=('inputs_'+('panel' if mid=='1332fa' else 'student')+'.json') if os.getenv('PR_CROSS')=='1' else 'inputs.json'
    return json.loads((C/name).read_text())

def snap(mid):
    if mid=='gpt-oss-20b': return A/'gpt-oss-20b-base'
    paths = list(HUB.glob(f'models--henryac--{mid}*/snapshots/*'))
    assert len(paths)==1,(mid,paths)
    return paths[0]

def rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]

def dumps(path, obj):
    path.write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')

def jsonl(path, recs):
    path.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in recs))

def prep():
    # Validate event identity on the entire output vocabulary, not just input strings.
    toks={m:AutoTokenizer.from_pretrained(snap(m)) for m in REF}; g=toks['1332fa']; vocab=g.get_vocab(); assert all(t.get_vocab()==vocab for t in toks.values())
    src=[r for r in rows(A/'examples.jsonl') if r['answer'] and 40<=r['index']<=59 and r['id'] not in {'IF-ifeval-55','agentic-glaive-57'}]; neu=rows(A/'neutral.jsonl')
    assert len(set((r['teacher'],r['cap'],r['id']) for r in src))==len(src); assert not {r['text'] for r in neu if r['split']=='fit'} & {r['text'] for r in neu if r['split']=='hold'}
    enc=lambda t,x:t.encode(x,add_special_tokens=False)
    audit={m:{k:0 for k in ['prompt_id_differences','answer_id_differences','neutral_id_differences']} for m in toks}
    data=[]; neutral=[]
    for r in src:
        p,y=enc(g,r['prompt']),enc(g,r['answer']); assert p and y
        for t in ('prompt','answer'):
            s=r[t]; ids=p if t=='prompt' else y
            assert g.decode(ids,clean_up_tokenization_spaces=False)==s, (r['id'],t,s)
            for m,tok in toks.items(): audit[m][t+'_id_differences']+=int(ids!=enc(tok,s))
        data.append(dict(teacher=r['teacher'],id=r['id'],cap=r['cap'],index=r['index'],nbytes=len(r['answer'].encode()),ids=p+y[:-1],npre=len(p),y=y))
    for r in neu:
        x=enc(g,r['text'])[:48];assert x
        for m,tok in toks.items(): audit[m]['neutral_id_differences']+=int(x!=enc(tok,r['text'])[:48])
        neutral.append(dict(split=r['split'],ids=x))
    data.sort(key=lambda z:len(z['ids'])); dumps(C/'inputs.json',[data,neutral]); dumps(O/'tokenizer_audit.json',dict(examples=len(data),neutral=len(neutral),shared_vocab=len(vocab),differences=audit))
    print('PREP_DONE',len(data),audit,flush=True)

def padded(rs):
    ids=[torch.tensor(z['ids'],device='cuda') for z in rs]; return pad_sequence(ids,batch_first=True)

def chunks(xs):
    for i in range(0,len(xs),BS): yield xs[i:i+BS]

class Split:
    def __init__(self,mid):
        opts={}
        if mid=='gpt-oss-20b':
            from transformers import Mxfp4Config
            opts['quantization_config']=Mxfp4Config(dequantize=True)
        self.lm=AutoModelForCausalLM.from_pretrained(snap(mid),dtype=torch.bfloat16,device_map={'':'cuda:0'},use_kernels=False,**opts).eval()
        self.b=getattr(self.lm.model,'language_model',self.lm.model); self.cfg=self.b.config
        assert getattr(self.cfg,'num_kv_shared_layers',0)==0 and not getattr(self.cfg,'hidden_size_per_layer_input',0)
        self.ll=self.b.layers; self.types=self.cfg.layer_types; self.norm=self.b.norm; self.k=round(.30*len(self.ll)); self.V=self.lm.lm_head.weight.shape[0]
    @contextmanager
    def section(self,lo,hi,norm):
        self.b.layers=self.ll[lo:hi]; self.cfg.layer_types=self.types[lo:hi]; self.b.norm=norm
        try: yield
        finally: self.b.layers=self.ll; self.cfg.layer_types=self.types; self.b.norm=self.norm
    def lower(self,x):
        with self.section(0,self.k,nn.Identity()): return self.b(input_ids=x,use_cache=False).last_hidden_state
    def upper(self,h):
        with self.section(self.k,len(self.ll),self.norm): return self.b(inputs_embeds=h,use_cache=False).last_hidden_state
    def tok_loss(self, final, rs):
        h=torch.cat([z[r['npre']-1:len(r['ids'])] for z,r in zip(final,rs,strict=True)]); y=torch.tensor([v for r in rs for v in r['y']],device=h.device)
        assert len(h)==len(y); c=getattr(self.cfg,'final_logit_softcapping',None)
        nll=[]
        for hh,yy in zip(h.split(64),y.split(64),strict=True):
            lg=self.lm.lm_head(hh); lg=torch.tanh(lg/c)*c if c is not None else lg
            nll.extend(F.cross_entropy(lg.float(),yy,reduction='none').tolist())
        assert all(math.isfinite(v) for v in nll)
        out=[];i=0
        for r in rs:
            n=len(r['y']);out.append({k:r[k] for k in ('teacher','cap','id','index','nbytes')}|dict(ntok=n,nll=nll[i:i+n]));i+=n
        return out

def load(mid):
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('1','0')
    torch.cuda.set_per_process_memory_fraction(min(1,66_500_000_000/torch.cuda.get_device_properties(0).total_memory),0)
    return Split(mid)

def native(mid):
    m=load(mid); data,neu=inputs(mid); recs=[]; states={}
    for mode in ('fit','hold'):
        v=[]
        for rs in chunks([r for r in neu if r['split']==mode]):
            h=m.lower(padded(rs));v.extend(hh[:len(r['ids'])].cpu() for hh,r in zip(h,rs,strict=True))
        states[mode]=torch.cat(v)
    torch.save(states,C/f'neutral_{mid}.pt'); H=[]
    for b,rs in enumerate(chunks(data)):
        ids=padded(rs); h=m.lower(ids); f=m.upper(h)
        if not b:
            full=m.b(input_ids=ids,use_cache=False).last_hidden_state;err=(f-full).abs().max().item();assert err==0,(mid,err); del full
            native_logits=m.lm(input_ids=ids,use_cache=False,logits_to_keep=1).logits
            c=getattr(m.cfg,'final_logit_softcapping',None); hh=m.lm.lm_head(f[:,-1:]); own=torch.tanh(hh/c)*c if c is not None else hh
            logit_err=(own-native_logits).abs().max().item(); assert logit_err==0,logit_err
        H.append(h.cpu());recs.extend(m.tok_loss(f,rs))
    torch.save(H,C/f'lower_{mid}.pt');jsonl(O/f'native_{mid}.jsonl',recs)
    dumps(O/f'native_{mid}.meta.json',dict(snapshot=str(snap(mid)),k=m.k,width=m.cfg.hidden_size,depth=len(m.ll),vocab=m.V,parity=err,logit_parity=logit_err,examples=len(recs),peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
    print('NATIVE_DONE',mid,len(recs),flush=True)

def fit(student):
    p=REF[student]; xp,ys=[torch.load(C/f'neutral_{k}.pt',weights_only=True) for k in [p,student]]
    x,y=xp['fit'].float(),ys['fit'].float();mu=x.mean(0);mv=y.mean(0);x-=mu;y-=mv;s=y.norm()/x.norm();u,_,vh=torch.linalg.svd(x.T@ y,full_matrices=False);R=u@vh
    cm=dict(x=mu,y=mv,rot=R,scale=s);torch.save(cm,C/f'map_{student}.pt')
    def qual(X,Y,M,scale):
        h=(X@M)*scale;perm=torch.randperm(len(Y),generator=torch.Generator().manual_seed(443));return dict(cos=F.cosine_similarity(h,Y).mean().item(),shuffled_cos=F.cosine_similarity(h[perm],Y).mean().item(),r2=(1-(h-Y).square().sum()/Y.square().sum()).item())
    a,b=xp['hold'].float()-mu,ys['hold'].float()-mv;dumps(O/f'align_{student}.json',dict(student=student,panel=p,fit=len(x),hold=len(a),scale=float(s),p2s=qual(a,b,R,s),s2p=qual(b,a,R.T,1/s)))
    print('FIT_DONE',student,flush=True)

def graft(receiver):
    data,_=inputs(receiver);m=load(receiver)
    tasks=([(receiver,True)] if receiver in REF else [])+[(s,False) for s,p in REF.items() if p==receiver]
    for student,forward in tasks:
        p=REF[student];t=torch.load(C/f'map_{student}.pt',weights_only=True);src,dst,R,s=[t[k].cuda() for k in ('x','y','rot','scale')]
        if not forward:src,dst,R,s=dst,src,R.T,1/s
        donor=p if forward else student;direction='p2s' if forward else 's2p';hs=torch.load(C/f'lower_{donor}.pt',weights_only=True);recs=[]
        for h,rs in zip(hs,chunks(data),strict=True):
            h=(dst+((h.cuda().float()-src)@R)*s).to(torch.bfloat16);recs.extend(m.tok_loss(m.upper(h),rs))
        jsonl(O/f'{direction}_{student}.jsonl',recs); print('GRAFT_DONE',student,direction,'receiver',receiver,flush=True);del hs,R

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prep','native','fit','graft']);ap.add_argument('model',nargs='?');a=ap.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS',4)));torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode(): prep() if a.stage=='prep' else {'native':native,'fit':fit,'graft':graft}[a.stage](a.model)
