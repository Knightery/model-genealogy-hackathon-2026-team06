"""Teacher Replay reading (arXiv 2612.02822): if some probe prompts were training prompts, the effect sits in a subset of
prompts of a trained cell -> upper-tail statistics of the per-prompt residual should beat the mean. Public students only."""
from sc2 import run, pp
from sc1 import *
import collections
def cellq(ids,vals,fn):
    tch=np.array([k.split(':')[1] for k in ids]); cap=np.array([k.split(':',2)[2].split('-')[0] for k in ids]); M=np.full((4,8),np.nan)
    for i,c in enumerate(CAPS):
        for j,t in enumerate(TEACHERS):
            m=(tch==t)&(cap==c)
            if m.sum()>=10: M[i,j]=fn(vals[m])
    return M
stats={'mean':np.mean,'median':np.median,'q75':lambda x:np.quantile(x,.75),'q90':lambda x:np.quantile(x,.9),'top20':lambda x:np.sort(x)[-max(1,len(x)//5):].mean(),
       'bot20':lambda x:np.sort(x)[:max(1,len(x)//5)].mean(),'sd':np.std,'skew':lambda x:((x-x.mean())**3).mean()/x.std()**3,'frac_pos':lambda x:(x>0).mean()}
res=collections.defaultdict(lambda: dict(a=[],y=[],z=[]))
for s in PUB:
    K=key(s)
    if K.sum()==0: continue
    out=collections.defaultdict(list)
    for v in ('flat','c'):
        ids,grp,e,sig,R=run(s,v); ep=pp(e,grp); ep=ep/ep.std()
        for k,fn in stats.items(): out[k].append(cellq(ids,ep,fn))
    for k,Ms in out.items():
        Z=np.nanmean(Ms,0); ok=~np.isnan(Z); res[k]['a'].append(roc_auc_score(K[ok],Z[ok])); res[k]['y'].extend(K[ok]); res[k]['z'].extend(Z[ok])
for k,r in res.items(): print(f"{k:9s} pooled {roc_auc_score(r['y'],r['z']):.3f} mean {np.mean(r['a']):.3f} per-student "+' '.join(f'{a:.2f}' for a in r['a']))
