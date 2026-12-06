"""Score *after* forwards. Global relabel null exactly enumerates 8! shared teacher permutations."""
import argparse
import csv
import itertools
import json
import math
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

def rankdata(x):
    _,idx,cnt=np.unique(np.asarray(x).ravel(),return_inverse=True,return_counts=True)
    return (np.cumsum(cnt) - (cnt-1)/2)[idx]

def sign_p(w,l):
    return min(1., 2*sum(math.comb(w+l,j) for j in range(1+min(w,l)))/2**(w+l))

T=['large','beam','inkling','muse','ergo','maverick','large3','nemotron']; CAPS=['reasoning','math','IF','agentic']
G12=['1332fa','378bfb','d0f25b'];G31=['f1321c','fc7a68','d3b383'];G=G12+G31; O21=['5ea7dc','397bf0'];C=[G12[0],G31[0]]
METHODS=['none','direct','p2s','s2p','mix','uniform','oracle']
def read(f):
    d={}
    for l in f.read_text().splitlines():
        r=json.loads(l); k=(r['teacher'],r['cap'],r['id']);assert k not in d;d[k]=r
    return d

def build(root,oracle_id,base_graft=True):
    n={m:read(root/f'native_{m}.jsonl') for m in G}
    native={m:read(root/f'o21_{m}.jsonl') for m in O21 if (root/f'o21_{m}.jsonl').exists()}
    if oracle_id: native[oracle_id]=read(root/f'o21_{oracle_id}.jsonl')
    records=[];keys=set(n[C[0]])
    for m in G+list(k for k in native if k in O21):
        gem=m in G
        p=C[1] if m in G12 else C[0];base=C[0] if m in G12 else C[1] if m in G31 else oracle_id
        src=n[m] if gem else native[m];srcbase=n[base] if gem else (native[base] if base else None)
        if gem and base_graft:
            a,b=[read(root/f'{lab}_{m}.jsonl') for lab in ['p2s','s2p']]
            assert a.keys()==b.keys()==keys
        assert src.keys()==n[p].keys()==keys
        if srcbase is not None: assert srcbase.keys()==keys
        for t,c,i in sorted(keys):
            k=(t,c,i);r=src[k];nt=r['ntok'];rp=n[p][k];pl=np.array(rp['nll']);nb=rp['nbytes'];s=sum(r['nll']) if gem else r['student'];assert nt>0
            sums={'none':0.,'direct':float(pl.sum())}
            if srcbase is not None:
                assert nt==srcbase[k]['ntok'];sums['oracle']=sum(srcbase[k]['nll']) if gem else srcbase[k]['student']
            if gem and base_graft:
                al,bl=[np.array(v[k]['nll']) for v in (a,b)];assert len(al)==len(bl)==len(pl)==nt
                mix=math.log(3)-np.logaddexp(-pl,np.logaddexp(-al,-bl));uniform=math.log(3)-np.logaddexp(-pl,math.log(2/262144))
                sums.update(p2s=float(al.sum()),s2p=float(bl.sum()),mix=float(mix.sum()),uniform=float(uniform.sum()))
            records.append(dict(student=m,teacher=t,cap=c,id=i,ntok=nt,nbytes=nb,student_nll=s,**{f'{key}_delta':s-v for key,v in sums.items()}))
    return records

def bridge_rows(root):
    # True categorical mixture: match one ordinary ID per shared byte spelling;
    # leave every other symbol private. Each native/graft softmax retains its full mass.
    d=root/'cross';panel=read(d/'native_1332fa.jsonl'); base=read(d/'native_gpt-oss-20b.jsonl') if (d/'native_gpt-oss-20b.jsonl').exists() else None; recs=[]
    for m in O21:
        native,a,b=[read(d/f'{tag}_{m}.jsonl') for tag in ['native','p2s','s2p']];assert native.keys()==a.keys()==b.keys()==panel.keys()
        for k,r in native.items():
            S,D,A,B=[np.asarray(obj[k]['nll']) for obj in (native,panel,a,b)];n=len(S);assert len(D)==len(A)==len(B)==n
            mix=math.log(3)-np.logaddexp(-D,np.logaddexp(-A,-B));U=math.log(3)-np.logaddexp(-D,math.log(1/201088+1/262144));s=float(S.sum()); vv=dict(none=0.,direct=D.sum(),p2s=A.sum(),s2p=B.sum(),mix=mix.sum(),uniform=U.sum())
            if base is not None:
                assert base[k]['ntok']==n;vv['oracle']=sum(base[k]['nll'])
            recs.append({key:r[key] for key in ('teacher','cap','id','nbytes','ntok')}|dict(student=m,student_nll=s)|{f'{met}_delta':s-v for met,v in vv.items()})
    return recs

def csvwrite(f,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r));
    with f.open('w') as w:
        wr=csv.DictWriter(w,fields);wr.writeheader();wr.writerows(rows)

def cells(records,method,denom,subset,teachers):
    avail=Counter((r['student'],r['cap'],r['id']) for r in records if r['teacher'] in teachers);g=defaultdict(list)
    for r in records:
        m,t,c=r['student'],r['teacher'],r['cap']
        if t not in teachers or method+'_delta' not in r or (subset=='complete' and avail[m,c,r['id']]!=len(teachers)): continue
        g[m,c,t].append(r[method+'_delta']/r[denom])
    return {k:float(np.mean(v)) for k,v in g.items()},{k:len(v) for k,v in g.items()}

def evaluate(scores,keys,students,teachers,perms):
    # One forced first among eight. Exact ties on keyed caps are reported (no hits by arbitrary tie break).
    y=np.asarray([[keys[m][c][t]>0 for t in teachers] for m in students for c in CAPS]);s=np.asarray([[scores[m,c,t] for t in teachers] for m in students for c in CAPS]);assert np.isfinite(s).all()
    win=s==s.min(axis=1,keepdims=True); pos=y.any(axis=1); assert (win.sum(axis=1)[pos]==1).all(); W=win*pos[:,None]; K=len(teachers);ii=np.arange(K)
    hits=int((W*y).sum());P=int(y.sum());N=int(y.size-P);rank=rankdata(-s.ravel()).reshape(y.shape); base=P*(P+1)/2
    A=(y.T.astype(float)@rank);u=float(np.trace(A)-base);H=y.astype(int).T@W.astype(int);hn=H[ii,perms].sum(axis=1);un=A[ii,perms].sum(axis=1)-base
    rows=[];ctrl={};students_auc={}
    for j,m in enumerate(students):
        msk=slice(4*j,4*j+4);ym=y[msk];pp=int(ym.sum());nn=int(ym.size-pp); sub_s=s[msk];
        if pp==0: ctrl[m]=dict(negative_delta=int((sub_s<0).sum()),zero=int((sub_s==0).sum()),n=int(sub_s.size),range=[float(sub_s.min()),float(sub_s.max())])
        else: students_auc[m]=(rankdata(-sub_s).reshape(ym.shape)[ym].sum()-pp*(pp+1)/2)/(pp*nn)
        for h,c in enumerate(CAPS):
            i=j*4+h; top=[t for t,v in zip(teachers,win[i]) if v];keyed=[t for t,z in zip(teachers,y[i]) if z];rnk={t:1+int((s[i]<s[i,teachers.index(t)]).sum()) for t in keyed};rows.append(dict(student=m,cap=c,keyed=keyed,first=top,ranks=rnk,hit=bool(set(keyed)&set(top)) if keyed else None))
    return dict(hits=hits,keyed_caps=int(pos.sum()),positive_cells=P,negative_cells=N,negatives_from_controls=32*sum(m in C for m in students) if K==8 else 4*K*sum(m in C for m in students),pair_wins_ties_half=u,auc=u/(P*N),p_top_global=float(np.mean(hn>=hits)),p_auc_global=float(np.mean(un>=u)),permutations=len(perms),ctrl=ctrl,student_auc=students_auc,decisions=rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--res',required=True,type=Path);ap.add_argument('--keys',required=True,type=Path);ap.add_argument('--o21-base');ap.add_argument('--with-bridge',action='store_true');ap.add_argument('--direct-only',action='store_true');a=ap.parse_args()
    recs=build(a.res,a.o21_base,not a.direct_only);csvwrite(a.res/'responses.csv',recs);keys={f.stem[:6]:json.loads(f.read_text())['token_ground_truth'] for f in a.keys.glob('*.json')};allstudents=list(dict.fromkeys(r['student'] for r in recs));summary={};raw=[]
    settings=[('gemma',T,'ntok','all',G,recs),('all_native',T,'ntok','all',allstudents,recs),('gemma_bytes',T,'nbytes','all',G,recs),('gemma_complete',T,'ntok','complete',G,recs),('gemma_reasoning_teachers',[t for t in T if t not in ['large3','maverick']],'ntok','all',G,recs),('all_native_bytes',T,'nbytes','all',allstudents,recs)]
    if a.with_bridge:
        br=bridge_rows(a.res);csvwrite(a.res/'cross'/'responses.csv',br); both=[r for r in recs if r['student'] in G]+br
        settings += [('all',T,'ntok','all',G+O21,both),('all_bytes',T,'nbytes','all',G+O21,both),('all_complete',T,'ntok','complete',G+O21,both),('all_reasoning_teachers',[t for t in T if t not in ['large3','maverick']],'ntok','all',G+O21,both)]
    for scope,teachers,den,subset,st,dataset in settings:
        perms=np.array(list(itertools.permutations(range(len(teachers)))));summary[scope]={}
        for met in METHODS:
            sc,ns=cells(dataset,met,den,subset,teachers)
            if not all((m,c,t) in sc for m in st for t in teachers for c in CAPS):continue
            v=evaluate(sc,keys,st,teachers,perms);summary[scope][met]=v
            if scope in ('all','all_native','gemma'):
                for (m,c,t),z in sc.items():
                    if m in st:raw.append(dict(scope=scope,student=m,cap=c,teacher=t,method=met,mean_delta=z,n_answers=ns[m,c,t],key=keys[m][c][t]))
                print(scope,met,v['hits'],v['keyed_caps'],v['positive_cells'],v['auc'],v['p_top_global'],v['p_auc_global'])
            if met=='mix':
                direct=summary[scope]['direct'];x=[(r['hit'],d['hit']) for r,d in zip(v['decisions'],direct['decisions']) if r['keyed']];w=x.count((True,False));l=x.count((False,True));v['paired_vs_direct']={'mix_only':w,'direct_only':l,'ties':len(x)-w-l,'two_sided_sign':sign_p(w,l)}
    csvwrite(a.res/'cells.csv',raw);(a.res/'metrics.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
