"""Read one public checkpoint OR the unrelated Qwen reference. No keys, other models, or generations are input.\n"""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import gzip, hashlib, itertools, json, random, sys
from collections import defaultdict
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
W=Path.home()/'wg'; sys.path.insert(0,str(W/'agents/FwdGain')); import fwd
OUT=W/'results/PromptSwap'; OUT.mkdir(parents=True,exist_ok=True)
SID=sys.argv[1]; PUBLIC={'378bfb','d0f25b','5ea7dc','397bf0','1332fa'}
assert SID in PUBLIC|{'Qwen25_7B'}
def digest(x):return hashlib.sha256(x.encode()).hexdigest()
def lpfile(rows,fp):
    with gzip.open(fp,'wt',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')

def main():
    data=W/'agents/FwdGain/data'; prompts={p['id']:p for p in json.load(open(W/'agents/FuncGrad/data/prompts/all.json'))}; groups=defaultdict(list)
    for key in prompts: groups[key.rsplit('-',1)[0]].append(key)
    # A cyclic derangement per source dataset keeps the two wrong prompts distinct and balanced.
    neg={}
    for g,ks in sorted(groups.items()):
        ks=sorted(ks); random.Random('PromptSwap-1:'+g).shuffle(ks); assert len(ks)>=3
        for i,k in enumerate(ks): neg[k]=(ks[(i+1)%len(ks)],ks[(i+2)%len(ks)])
    if SID=='Qwen25_7B':
        loc=str(next((W/'hf/ref/models--Qwen--Qwen2.5-7B-Instruct/snapshots').iterdir()))
    else: loc=fwd.snap(SID)
    tok=AutoTokenizer.from_pretrained(loc,local_files_only=True); pad=tok.pad_token_id if tok.pad_token_id is not None else 0
    def prefix(p):
        msgs=([{'role':'system','content':p['system']}] if p['system'] else [])+[{'role':'user','content':p['user']}]
        text=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if '<|start|>assistant' in text and not text.endswith('<|channel|>final<|message|>'): text+='<|channel|>final<|message|>'
        return tok.encode(text,add_special_tokens=False)
    pre={k:prefix(p) for k,p in prompts.items()}; items=[]; meta=[]; empty=0; skipped=0
    for file,kind in [('corpus_raw.jsonl','teacher'),('corpus_extra_other.jsonl',None)]:
        with open(data/file) as f:
            for line in f:
                r=json.loads(line)
                if kind and r['kind']!=kind: continue
                pid=r['prompt_id']; s=r['source']; c=r['cap']; text=((r.get('reasoning') or '').strip() or (r.get('content') or '').strip()).encode('utf-8')[:160].decode('utf-8',errors='ignore'); n=len(text.encode())
                if n<16: empty+=1; continue
                tgt=tok.encode(text,add_special_tokens=False)
                if not tgt or any(t in tok.all_special_ids for t in tgt): skipped+=1;continue
                ids=(pid,*neg[pid]);meta.append((pid,s,c,text,n,ids))
                for pp in ids: items.append({'ids':pre[pp]+tgt,'n_pre':len(pre[pp])})
    print(f'PANEL {SID} rows={len(meta)} triplets empty_or_short={empty} special={skipped} maxlen={max(map(lambda i:len(i["ids"]),items))}',flush=True)
    if SID=='Qwen25_7B':model=AutoModelForCausalLM.from_pretrained(loc,dtype=torch.bfloat16,device_map={'':'cuda:0'},local_files_only=True,use_kernels=False).eval()
    else:model=fwd.load_model(SID,None,[0]);
    dev=model.get_input_embeddings().weight.device
    fwd.score(model,items,dev,pad,10000,SID)
    out=[]
    for j,(pid,s,c,text,n,ids) in enumerate(meta):
        trip=items[3*j:3*j+3]; assert len(set(tuple(i['ids'][i['n_pre']:]) for i in trip))==1
        scores=[sum(i['lp']) for i in trip];assert all(torch.isfinite(torch.tensor(scores)))
        out.append(dict(source=s,cap=c,prompt=pid,contexts=ids,target=text,bytes=n,tokens=len(trip[0]['lp']),total_lp=scores))
    dst=OUT/(SID+'.jsonl.gz');tmp=dst.with_suffix('.tmp');lpfile(out,tmp);tmp.replace(dst);print('DONE',SID,len(out),flush=True)
if __name__=='__main__': main()
