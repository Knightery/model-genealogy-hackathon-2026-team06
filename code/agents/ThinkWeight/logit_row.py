"""Cheap hybrid ablation: exact true-class logit gradient times a student's own row score.
Uses ONLY its own cached teacher forward logprobs, independent tokenizer and raw teacher text.
Not a weight-gradient estimate. See PROPOSAL.md for the approximations.
"""
import argparse
import gzip
import hashlib
import json
from collections import Counter,defaultdict

import numpy as np
from scipy.stats import rankdata
from tokenizers import Tokenizer

from lexical import ROOT,TOKENIZER
from vocab_profile import read_teachers,TEA,CAP

OUT=ROOT/'results/ThinkWeight'
PUBLIC={'397bf0':'O21','5ea7dc':'O21','fe289b':'L70','378bfb':'G12','d0f25b':'G12','fc7a68':'G31','d3b383':'G31'}


def get_panel(sid,fam,teachers):
    tok=Tokenizer.from_file(str(ROOT/'data'/f'tokenizer_{TOKENIZER[fam]}.json'))
    rows={r['text_id']:r for b in teachers.values() for r in b.values()}
    with np.load(ROOT/'results/Solo'/f'{"tied" if fam.startswith("G") else "untied"}_{fam}.npz') as z:
        raw=z[('E3s_' if fam.startswith('G') else 'E2_')+sid]
    sens=(rankdata(raw)-.5)/len(raw)-.5
    logp=ROOT/'results/FwdGain'/f'lp_{sid}.jsonl.gz'
    docs=defaultdict(dict)
    with gzip.open(logp,'rt') as f:
        for l in f:
            r=json.loads(l)
            if r['variant']!='c' or r['text_id'] not in rows:continue
            t=rows[r['text_id']]; ids=np.array(tok.encode(t['content'].strip(),add_special_tokens=False).ids[:512],dtype=int); lp=np.array(r['tok_lp'])
            if r['n_a']!=0 or len(ids)!=len(lp) or not np.all(np.isfinite(lp)) or np.any(lp>.001):
                raise ValueError((r['text_id'],len(ids),len(lp),'incompatible native span; do not approximate'))
            key=t['cap'],t['prompt_id'];
            if t['source'] in docs[key]:raise ValueError('duplicate')
            docs[key][t['source']]=(ids,lp)
    # All-eight complete prompts; do not let length/truncation or teacher absences drive the score.
    panels={};counts=Counter()
    for k,docs_ in docs.items():
        if set(docs_)!=set(TEA):continue
        n=min(64,*(len(docs_[t][0]) for t in TEA))
        if n<8:continue
        panels[k]={t:(docs_[t][0][:n],docs_[t][1][:n]) for t in TEA};counts[k[0]]+=1
    return sens,panels,counts


def score(sid,fam,teachers):
    R,panels,counts=get_panel(sid,fam,teachers)
    matrix={}; cases=[]; vocab_n=len(R)
    for cap in CAP:
        ps=sorted((k for k in panels if k[0]==cap), key=lambda k:hashlib.sha256(('TW-logit-v1:'+k[1]).encode()).digest());
        if len(ps)<4:raise ValueError(f'insufficient matched prompts in {cap}: {len(ps)}')
        for fold in (0,1):
            train=ps[1-fold::2]; test=ps[fold::2]
            # At held-out target v, nuisance = mean u for the SAME token on OTHER prompts
            # and OTHER teachers, with 8 pseudo-observations at the others' cap mean.
            sums=np.zeros((len(TEA),vocab_n)); nums=np.zeros_like(sums)
            for key in train:
                for j,t in enumerate(TEA):
                    v,l=panels[key][t]; np.add.at(sums[j],v,1-np.exp(l));np.add.at(nums[j],v,1)
            for key in test:
                values=[]
                for j,t in enumerate(TEA):
                    v,lp=panels[key][t];su=sums.sum(0)-sums[j];nn=nums.sum(0)-nums[j]
                    u=1-np.exp(lp); dif=u-(su[v]+8*su.sum()/nn.sum())/(nn[v]+8)
                    r=R[v]; cov=-np.mean((r-r.mean())*dif)
                    values.append([cov,-np.mean(dif),lp.mean(),np.mean(r)])
                vals=np.array(values);vals-=vals.mean(axis=0);cases.append(dict(cap=cap,prompt=key[1],fold=fold,values=vals.tolist()))
        for name,i in [('row_x_gradient',0),('gradient_only',1),('nll_easy',2),('row_only',3)]:
            matrix.setdefault(name,{})[cap]=dict(zip(TEA,map(float,np.array([c['values'] for c in cases if c['cap']==cap]).mean(axis=0)[:,i])))
    return dict(public_id=sid,family=fam,counts=counts,methods=matrix,paired_prompt_scores=cases,
        teacher_axis=TEA,prompt_method_axis=['row_x_gradient','gradient_only','nll_easy','row_only'])


def validate(records):
    # Freeze all scores before opening keys. In a genuinely new endpoint only score() runs.
    rows=[];rng=np.random.default_rng(7040);perms=[rng.permutation(8) for _ in range(999)]
    for rec in records:
        sid=rec['public_id'];p,=(ROOT/'data/keys').glob(sid+'*.json');key=json.loads(p.read_text())['ground_truth']
        for cap in CAP:
            y=np.array([bool(key[cap][t]) for t in TEA]);
            if not y.any():continue
            test=np.array([x['values'] for x in rec['paired_prompt_scores'] if x['cap']==cap]); fold=np.array([x['fold'] for x in rec['paired_prompt_scores'] if x['cap']==cap]);
            for j,k in enumerate(rec['prompt_method_axis']):
                pred=np.array([rec['methods'][k][cap][t] for t in TEA]);hit=pred==pred.max(); winners=np.flatnonzero(hit)
                rows.append(dict(id=sid,cap=cap,method=k,top1=float(y[winners].mean()),winner=[TEA[w] for w in winners],
                    fold_winners=[TEA[test[fold==f,:,j].mean(0).argmax()] for f in (0,1)],
                    ranks={t:float(rankdata(-pred)[i]) for i,t in enumerate(TEA) if y[i]},null=[float(y[perm][winners].mean()) for perm in perms]))
    metrics={}
    for method in records[0]['prompt_method_axis']:
        sub=[r for r in rows if r['method']==method];real=sum(r['top1'] for r in sub);nu=np.array([r['null'] for r in sub]).sum(0)
        metrics[method]=dict(hits=real,groups=len(sub),mean_null=float(nu.mean()),p_ge=float((1+(nu>=real).sum())/(1+len(nu))))
    for r in rows:del r['null']
    return dict(metrics=metrics,by_active_cap=rows,available_ids=[r['public_id'] for r in records])


def main():
    p=argparse.ArgumentParser();p.add_argument('--ids',nargs='+',choices=PUBLIC,default=None);args=p.parse_args()
    ids=args.ids or [k for k in PUBLIC if (ROOT/'results/FwdGain'/f'lp_{k}.jsonl.gz').exists()]
    if not ids: raise ValueError('no public forward results yet')
    groups,_=read_teachers();recs=[score(k,PUBLIC[k],groups) for k in ids];OUT.mkdir(exist_ok=True)
    for r in recs:(OUT/f'logit_row_{r["public_id"]}.json').write_text(json.dumps(r,allow_nan=False)+'\n')
    v=validate(recs);(OUT/'logit_row_eval.json').write_text(json.dumps(v,indent=1,allow_nan=False)+'\n');print(ids,v['metrics'])

if __name__=='__main__':main()
