"""Validate on mapped keys only; freeze donor/recipient layers before test."""
import argparse
import itertools
import json

import torch
from infer import OUT,atomic_json,load,score,facts


@torch.inference_mode()
def run_pair(a,b,tok,lm,rb,native,rows,batch):
    dest=OUT/f'maps_{a}_{b}'; meta=json.loads((dest/'meta.json').read_text()); ns=native['encoded']
    assert native['sha256']==meta['sha256']
    v=meta['val']; t=meta['test']; ctr=['rot','self','random','shuffle','unchanged']
    def run(swaps,z,layer,offset):
        pred=[None]*len(swaps)
        order=sorted(range(len(swaps)),key=lambda k:len(ns[swaps[k][1]]['prompt'])+len(ns[swaps[k][0]]['ans']))
        for j in range(0,len(order),batch):
            ix=order[j:j+batch]; eg=[(ns[swaps[k][1]],ns[swaps[k][0]]['ans'],None if z is None else z[k+offset]) for k in ix]
            pv,_=score(lm,eg,layer=layer)
            for k,p in zip(ix,pv): pred[k]=p
        return pred
    val=[]; best=None
    for i,j in sorted([tuple(map(int,s.split('_'))) for s in meta['scales']]):
        maps=torch.load(dest/f'{i}_{j}.pt',weights_only=True,mmap=True); pred=run(v,maps['rot'],j,0)
        k=sum(ns[s]['ans']==p for (s,d),p in zip(v,pred)); val.append(dict(layers=[i,j],k=k,n=len(v),pred=pred))
        if best is None or k>best[0]: best=(k,i,j)
    _,i,j=best; maps=torch.load(dest/f'{i}_{j}.pt',weights_only=True,mmap=True); pset={}
    for cond in ctr:
        if cond=='unchanged': pset[cond]=run(t,None,None,0)
        elif cond=='self': pset[cond]=run(t,rb[j][[s for s,d in t]],j,0)
        else: pset[cond]=run(t,maps[cond],j,len(v))
    out=[]
    for k,(s,d) in enumerate(t):
        assert rows[s]['split']==rows[d]['split']=='test' and rows[s]['relation']==rows[d]['relation']
        assert (rows[s]['prefix'],rows[s]['suffix'])==(rows[d]['prefix'],rows[d]['suffix'])
        target=ns[s]['ans']; preds={name:p[k] for name,p in pset.items()}
        out.append(dict(src=s,dst=d,relation=rows[s]['relation'],target=target,host=ns[d]['ans'],pred=preds,**{name:pred==target for name,pred in preds.items()}))
    decoded=[]
    for r in out:
        if len(decoded)<3 and r['rot'] and not r['random']:
            s=rows[r['src']];d=rows[r['dst']]; decoded.append(dict(donor=s['subject'],prompt=d['prefix']+d['subject']+d['suffix'],answer=s['answer'],pred={k:tok.decode(p) for k,p in r['pred'].items()}))
    atomic_json(OUT/f'pair_{a}_{b}.json',dict(donor=a,recipient=b,layers=[i,j],validation=val,val_pairs=v,ntrain=meta['ntrain'],mutual=meta['mutual'],scale=meta['scales'][f'{i}_{j}'],test=out,decoded_examples=decoded))
    print(f'PAIR_DONE {a}->{b} layers={i},{j} n={len(out)} '+' '.join(f'{c}={sum(r[c] for r in out)}' for c in ctr),flush=True)


@torch.inference_mode()
def main(args):
    b=args.recipient; tok,lm,cfg=load(b); rb=torch.load(OUT/f'keys_{b}.pt',weights_only=True,mmap=True); native=json.loads((OUT/f'native_{b}.json').read_text()); rows=facts()
    for a in args.donors: run_pair(a,b,tok,lm,rb,native,rows,args.batch)
    if args.style:
        from style import run
        run(b,tok,lm,cfg)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('recipient'); ap.add_argument('donors',nargs='+'); ap.add_argument('--batch',type=int,default=48);ap.add_argument('--style',action='store_true'); main(ap.parse_args())
