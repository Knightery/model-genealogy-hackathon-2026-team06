"""Native, teacher-forced greedy exact-answer recall and one-position intervention.
Right padding is downstream of all scored tokens in a causal decoder. Reading
all teacher-forced argmaxes is exactly a match to the entire greedy prefix iff
ALL tokens match (after a mismatch later predictions are not free generation).
"""
import argparse
import glob
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get('SWAP_OUT', '/home/team06/wg/results/PlatoSwap'))
HUB = '/var/cache/genealogy-hackathon/hub'
BATCH = 48
DEPTHS = [.22, .30, .38]
logging.disable_progress_bar()


def atomic_json(path, data):
    temp = path.with_suffix('.tmp'); temp.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False)); temp.replace(path)


def load(m):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == os.environ.get('SWAP_GPU', '1')
    torch.cuda.set_per_process_memory_fraction(min(1., 67.0e9/torch.cuda.get_device_properties(0).total_memory))
    ds = glob.glob(f'{HUB}/models--henryac--{m}*/snapshots/*'); assert len(ds)==1, ds
    d=ds[0]; cfg = AutoConfig.from_pretrained(d).get_text_config()
    tok=AutoTokenizer.from_pretrained(d)
    # Load the untouched multimodal checkpoint normally, then keep its text backbone.
    lm, info=AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16, device_map={'':'cuda:0'}, use_kernels=False, output_loading_info=True)
    for field in ['missing_keys','mismatched_keys','error_msgs']:
        if info.get(field): raise ValueError((m,field,str(info[field])[:600]))
    if hasattr(lm.model,'language_model'): lm.model=lm.model.language_model
    lm.eval(); assert len(lm.model.layers)==cfg.num_hidden_layers
    return tok,lm,cfg


def facts():
    return [json.loads(s) for s in (ROOT/'facts.jsonl').read_text().splitlines()]


def encode(tok, cfg, rows):
    enc=lambda s: tok.encode(s, add_special_tokens=False)
    out=[]; bos=[] if cfg.bos_token_id is None else [cfg.bos_token_id]
    for r in rows:
        sub=r['prefix']+r['subject']; p=sub+r['suffix']; full=p+' '+r['answer']
        a,b,c=enc(sub),enc(p),enc(full)
        # Reject token-boundary merges rather than transplant a state that saw part of the suffix.
        if a!=b[:len(a)] or len(a)>=len(b) or b!=c[:len(b)] or len(c)<=len(b): out.append(None); continue
        out.append(dict(prompt=bos+b,pos=len(bos)+len(a)-1,ans=c[len(b):]))
    return out


def score(lm, examples, capture=(), layer=None):
    """examples = (recipient-encoded input, donor answer ids, optional replacement key)."""
    inputs=[e['prompt']+ans[:-1] for e,ans,_ in examples]
    x=pad_sequence([torch.tensor(i) for i in inputs],batch_first=True,padding_value=0).cuda()
    ar=torch.arange(len(examples),device='cuda'); pos=torch.tensor([e['pos'] for e,_,_ in examples],device='cuda')
    states={}; handles=[]
    def hook(i):
        def extract(_m,_in,h): states[i]=h[ar,pos].cpu()
        return extract
    for i in capture: handles.append(lm.model.layers[i-1].register_forward_hook(hook(i)))
    if layer is not None:
        z=torch.stack([v for _,_,v in examples]).to(device='cuda',dtype=torch.bfloat16)
        def replace(_m,_in,h): h[ar,pos]=z; return h
        handles.append(lm.model.layers[layer-1].register_forward_hook(replace))
    try:
        h=lm.model(input_ids=x,use_cache=False).last_hidden_state
    finally:
        for handle in handles: handle.remove()
    ii=[]; jj=[]; ans_lens=[]
    for n,(e,answer,_) in enumerate(examples):
        start=len(e['prompt'])-1; ii.extend([n]*len(answer)); jj.extend(range(start,start+len(answer))); ans_lens.append(len(answer))
    # Apply the native head and soft-cap in model dtype; only predict needed positions.
    hs=h[ii,jj]; pred=[]
    for chunk in hs.split(64):
        logits=lm.lm_head(chunk); cap=getattr(lm.config.get_text_config(),'final_logit_softcapping',None)
        if cap: logits=(logits/cap).tanh()*cap
        pred.append(logits.argmax(-1).cpu())
    return [v.tolist() for v in torch.cat(pred).split(ans_lens)],states


@torch.inference_mode()
def extract(m, batch):
    rows=facts(); tok,lm,cfg=load(m); enc=encode(tok,cfg,rows)
    layers=[round(f*len(lm.model.layers)) for f in DEPTHS]
    keys={l:torch.zeros(len(rows),cfg.hidden_size,dtype=torch.bfloat16) for l in layers}
    order=sorted((i for i,e in enumerate(enc) if e),key=lambda i:len(enc[i]['prompt'])+len(enc[i]['ans']))
    pred=[None]*len(rows)
    for j in range(0,len(order),batch):
        ids=order[j:j+batch]; p,h=score(lm,[(enc[i],enc[i]['ans'],None) for i in ids],capture=layers)
        for i,v in zip(ids,p): pred[i]=v
        for l in layers: keys[l][ids]=h[l]
    known=[bool(e and e['ans']==p) for e,p in zip(enc,pred)]
    torch.save(keys,OUT/f'keys_{m}.pt')
    atomic_json(OUT/f'native_{m}.json',dict(model=m,layers=layers,encoded=enc,pred=pred,known=known,sha256=hashlib.sha256((ROOT/'facts.jsonl').read_bytes()).hexdigest(),torch=torch.__version__,model_class=type(lm).__name__,peakGB=torch.cuda.max_memory_reserved()/1e9))
    print(f'EXTRACTED {m}: known={sum(known)}/{len(rows)}; valid={len(order)}; peakGB={torch.cuda.max_memory_reserved()/1e9:.2f}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('model'); p.add_argument('--batch',type=int,default=BATCH); a=p.parse_args(); extract(a.model,a.batch)
