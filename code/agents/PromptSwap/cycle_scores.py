"""Equal-marginal histories: can an interaction template tell the two assignments apart? Public only."""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
P=Path(__file__).resolve().parents[2]; O=P/'results/PromptSwap'
T=('large','beam','inkling','muse','ergo','maverick','large3','nemotron'); C=('reasoning','math','IF','agentic')
S=('378bfb','d0f25b','397bf0','5ea7dc','fe289b','1332fa','f1321c','fc7a68','d3b383')

def dbl(x):return x-x.mean(-1,keepdims=True)-x.mean(-2,keepdims=True)+x.mean((-2,-1),keepdims=True)
def unit(x):return x/np.maximum(1e-16,np.linalg.norm(x,axis=-1,keepdims=True))
def mat(j):return np.array([[j[t][c]['lp']/j[t][c]['n_chars'] for c in C] for t in T])
def exposures(m):
 j=json.load(open(P/f'results/LoraSpill/spill_{m}.json'));before=mat(j['lp0']);return np.array([[mat(j['adapters'][f'{t}|{c}'])-before for c in C] for t in T]);

def main():
 q=exposures('qwen25_7b');g=exposures('granite33_8b');f=unit(dbl(q.mean((0,1))).ravel());
 def proj(x):
  v=dbl(x).reshape(*x.shape[:-2],32);return unit(v-((v@f)[...,None]*f))
 q,g=proj(q),proj(g); rr=json.load(open(P/'results/FableUnmask/cells_v0.json'));assert tuple(rr['_meta']['cols'])==T and tuple(rr['_meta']['rows'])==C
 xx={s:np.array(rr[s]['resid']).T for s in S}; rawn=0;passes=[0,0];controls=[0,0];both=both_sham=0; rows=[]; synt=[]
 for a,b in combinations(range(len(T)),2):
  for c,d in combinations(range(len(C)),2):
   template=lambda x,c,d:unit(x[a,c]+x[b,d])-unit(x[a,d]+x[b,c]);k=template(q,c,d);ks=template(q,(c+1)%4,(d+1)%4)
   obs=[unit(g[a,c]+g[b,d]),unit(g[a,d]+g[b,c])];p=[float(z@k) for z in obs];n=[float(z@ks) for z in obs];
   passes[0]+=p[0]>0;passes[1]+=p[1]<0;controls[0]+=n[0]>0;controls[1]+=n[1]<0;both+=p[0]>0 and p[1]<0;both_sham+=n[0]>0 and n[1]<0;rawn+=1
   synt.append(dict(teachers=[T[a],T[b]],caps=[C[c],C[d]],diag_off_scores=p,diag_off_sham=n))
   for s,x in xx.items():
    rows.append(dict(id=s,t=[T[a],T[b]],c=[C[c],C[d]],score=float(proj(x)@k),baseline=float(x[a,c]+x[b,d]-x[a,d]-x[b,c]),sham=float(proj(x)@ks)))
 # All votes are on disk before public keys are opened.
 (O/'cycle_votes.json').write_text(json.dumps(dict(synthetic=synt,public_unkeyed=rows)))
 keys={s:json.load(open(next((P/'data/keys').glob(s+'*.json'))))['ground_truth'] for s in S};out={};raw_public=0
 for r in rows:
  a,b=r['t'];c,d=r['c'];s=r['id'];tr=keys[s]; four=[tr[x].get(t,0)>0 for t,x in ((a,c),(b,d),(a,d),(b,c))];
  if four not in ([1,1,0,0],[0,0,1,1]):continue
  obs=1 if four[0] else -1;rv=out.setdefault(s,dict(n=0,template=0,baseline=0,sham=0));rv['n']+=1;raw_public+=1
  for key,v in [('template','score'),('baseline','baseline'),('sham','sham')]:rv[key]+=int(r[v]*obs>0)
 report=dict(n_linearized=rawn,pass_each=passes,both=both,sham_each=controls,both_sham=both_sham,n_keyed_swaps=raw_public,public=out)
 print(json.dumps(report,indent=2));(O/'cycle_results.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
