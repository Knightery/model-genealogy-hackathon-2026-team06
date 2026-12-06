import json,glob,collections,numpy as np
from tokenizers import Tokenizer
P={p['id']:p for p in json.load(open('prompts/all.json'))}
CAPS=['reasoning','math','IF','agentic']
def load_outputs():
    out=collections.defaultdict(list)
    for f in glob.glob('teacher_out/*.json'):
        j=json.load(open(f)); txt=(j.get('reasoning') or '')+'\n'+(j.get('content') or '')
        out[(j['teacher'],j['cap'])].append((j['id'],txt))
    return out
def count_matrix(tokfile,V,include_prompt=False):
    tok=Tokenizer.from_file(tokfile); out=load_outputs(); src=sorted(out); C=np.zeros((len(src),V),np.float32); ntok=[]
    for i,s in enumerate(src):
        texts=[t for _,t in out[s]]+([ (P[i_]['system'] or '')+'\n'+P[i_]['user'] for i_,_ in out[s]] if include_prompt else [])
        n=0
        for e in tok.encode_batch(texts,add_special_tokens=False):
            ids=np.array(e.ids,dtype=np.int64); ids=ids[ids<V]; np.add.at(C[i],ids,1); n+=len(ids)
        ntok.append(n)
    return src,C,np.array(ntok),tok
