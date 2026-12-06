"""Two literature refinements of the panel residual, public students only:
 (a) offline-LiRA per-text scale: each ref is predicted from the other refs; RMS of those residuals per text = sigma_text;
     cell statistic = inverse-variance weighted mean of the student's residual (and its t).
 (b) DistillDetect rule (ii)/per-probe win rate: per prompt, rank the 8 teachers by residual; cell = mean within-prompt rank."""
from sc1 import *
import collections
def run(id6, v):
    ids,y,X=table(id6,v,'mean'); grp=np.array([k.split(':',2)[2] for k in ids])
    def cf(y,X):
        e=np.zeros_like(y)
        for tr,te in GroupKFold(6).split(X,y,grp): e[te]=y[te]-Ridge(alpha=1.0).fit(X[tr],y[tr]).predict(X[te])
        return e
    e=cf(y,X)
    R=np.array([cf(X[:,j],np.delete(X,j,1)) for j in range(X.shape[1])])      # refs x texts
    sig=np.sqrt((R**2).mean(0))
    return ids,grp,e,sig,R
def pp(e,grp):
    e=e.copy()
    for g in set(grp): e[grp==g]-=e[grp==g].mean()
    return e
def cellstat(ids,vals,w=None):
    tch=np.array([k.split(':')[1] for k in ids]); cap=np.array([k.split(':',2)[2].split('-')[0] for k in ids]); M=np.full((4,8),np.nan)
    for i,c in enumerate(CAPS):
        for j,t in enumerate(TEACHERS):
            m=(tch==t)&(cap==c)
            if m.sum()>=3:
                if w is None: s=vals[m]; M[i,j]=s.mean()/(s.std(ddof=1)/np.sqrt(len(s)))
                else: ww=w[m]; mu=(ww*vals[m]).sum()/ww.sum(); M[i,j]=mu*np.sqrt(ww.sum())
    return M

import collections
res=collections.defaultdict(lambda: dict(a=[],y=[],z=[]))
for s in PUB:
    K=key(s)
    if K.sum()==0: continue
    out=collections.defaultdict(list)
    for v in ('flat','c'):
        ids,grp,e,sig,R=run(s,v); ep=pp(e,grp)
        out['t_pp'].append(cellstat(ids,ep))
        out['lira_w'].append(cellstat(ids,ep,1/np.maximum(sig,np.quantile(sig,0.1))**2))
        out['lira_z'].append(cellstat(ids,ep/np.maximum(sig,np.quantile(sig,0.1))))
        # per-prompt rank of teacher among the teachers present for that prompt (higher residual -> higher rank score)
        rk=np.zeros_like(e)
        for g in set(grp):
            m=np.where(grp==g)[0]; rk[m]=(np.argsort(np.argsort(e[m]))+0.5)/len(m)
        out['rank'].append(cellstat(ids,rk-0.5))
        # placebo-ref null: same statistic for each ref (predicted from the others) -> z of student cell vs refs' cells
        refc=np.array([cellstat(ids,pp(R[j],grp)) for j in range(R.shape[0])])
        out['vs_refcells'].append((cellstat(ids,ep)-refc.mean(0))/refc.std(0,ddof=1))
    for k,Ms in out.items():
        Z=np.nanmean(Ms,0); ok=~np.isnan(Z); a=roc_auc_score(K[ok],Z[ok]); res[k]['a'].append(a); res[k]['y'].extend(K[ok]); res[k]['z'].extend(Z[ok])
for k,r in res.items(): print(f"{k:12s} pooled {roc_auc_score(r['y'],r['z']):.3f} mean {np.mean(r['a']):.3f} per-student "+' '.join(f'{a:.2f}' for a in r['a']))
