"""fg.py's exact encodings/target spans, memory-bounded decoder+head scoring."""
import json,os,sys,time
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,'/home/team06/wg/agents/FuncGrad')
import fg
import torch
from torch.nn import functional as F
from gemma import load,snap,O,AutoTokenizer

@torch.inference_mode()
def main():
    mid=sys.argv[1];tok=AutoTokenizer.from_pretrained(snap(mid));rows=fg.load_texts(960); items=fg.items(tok,rows,2304);m=load(mid);t0=time.monotonic();out=[]
    for it in sorted(items,key=lambda o:len(o['ids'])):
        r=rows[it['row']];ids=torch.tensor(it['ids'],device='cuda');start,split=it['n_pre'],it['split'];hs=m.b(input_ids=ids[:-1][None,:],use_cache=False).last_hidden_state[0,start-1:]; ys=ids[start:]; c=m.cfg.final_logit_softcapping; nl=[]
        for h,y in zip(hs.split(256),ys.split(256),strict=True):
            lg=m.lm.lm_head(h); lg=torch.tanh(lg/c)*c if c else lg; nl.append(F.cross_entropy(lg.float(),y,reduction='none'))
        nl=torch.cat(nl); k=split-start;out.append({j:r[j] for j in ('teacher','cap','id')}|dict(variant=it['variant'],n_a=k,nll_a=nl[:k].sum().item(),n_b=len(nl)-k,nll_b=nl[k:].sum().item()))
        if len(out)%400==0:print('FULL_CHUNK',mid,len(out),len(items),round(time.monotonic()-t0),flush=True)
    assert len(out)==1561; (O/f'broad_native_{mid}.json').write_text(json.dumps(out,allow_nan=False));print('FULL_DONE',mid,len(out),flush=True)
if __name__=='__main__':main()
