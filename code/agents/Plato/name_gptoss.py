# Name what each gpt-oss student was trained on from its input-embedding rows + teacher text (CPU, no forward pass)
import numpy as np, json
from scipy.optimize import nnls
from name_lib import *
z=np.load('embed_gptoss_model_embed_tokens_weight.npz',allow_pickle=True); models=list(z['models']); l2=z['l2']; nch=z['nch']; V=l2.shape[1]
src,C,ntok,tok=count_matrix('tok_gptoss.json',V)
_,Cp,_,_=count_matrix('tok_gptoss.json',V,include_prompt=True)
print('sources',len(src),'tokens per source: min',ntok.min(),'max',ntok.max())
teachers=sorted({t for t,_ in src})
F=C/C.sum(1,keepdims=True)                                 # token frequency profile per source
seen=(C.sum(0)>0)
key={'397bf0':'math:beam  IF:ergo  agentic:large','5ea7dc':'math:beam  IF:ergo  agentic:large'}
for mi,m in enumerate(models):
    y=(nch[mi]>0).astype(np.float32); mag=l2[mi]
    print(f"\n=== {m[:6]}  rows changed {int(y.sum())}  key: {key.get(m[:6],'private')}")
    # capability level: of tokens that occur in capability-c text (any teacher), what fraction have a changed row?
    for c in CAPS:
        idx=[i for i,s in enumerate(src) if s[1]==c]; inc=(C[idx].sum(0)>0); other=(C[[i for i in range(len(src)) if i not in idx]].sum(0)>0)
        only=inc&~other
        print(f"  {c:9s} tokens in this capability's text: {int(inc.sum()):6d}, changed {y[inc].mean():.3f} | only in this capability: {int(only.sum()):5d}, changed {y[only].mean() if only.any() else float('nan'):.3f} | vocab baseline {y.mean():.3f}")
    # teacher level inside each capability: tokens a teacher uses that the other teachers do not (on the same prompts)
    print("  share of teacher-exclusive tokens whose row changed (per capability):")
    print("            "+" ".join(f"{t:>9s}" for t in teachers))
    for c in CAPS:
        row=[]
        for t in teachers:
            i=src.index((t,c)); others=[src.index((u,c)) for u in teachers if u!=t]
            excl=(C[i]>0)&(C[others].sum(0)==0)
            row.append(f"{y[excl].mean():.3f}/{int(excl.sum()):4d}" if excl.sum()>=20 else "    n/a   ")
        print(f"  {c:9s} "+" ".join(row))
    # NNLS: sqrt row displacement ~ sum_s w_s sqrt(freq_s) over tokens seen in any teacher text
    X=np.sqrt(F[:,seen]).T.astype(np.float64); X/=np.linalg.norm(X,axis=0,keepdims=True); yy=np.sqrt(mag[seen]).astype(np.float64)
    w,_=nnls(X,yy); w=w/ (w.sum()+1e-12)
    print("  NNLS weight share per source (rows = capability):")
    for c in CAPS: print(f"  {c:9s} "+" ".join(f"{w[src.index((t,c))]:9.3f}" for t in teachers))
