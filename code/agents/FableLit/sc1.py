from load import *
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
import warnings; warnings.filterwarnings('ignore')
R=refs(); names=list(R)
def feat(d, kind):
    t=d['tok']
    if len(t)<8: return None
    if kind=='mean': return t.mean()
    if kind.startswith('first'): k=int(kind[5:]); return t[:k].mean()
    if kind.startswith('skip'): k=int(kind[4:]); return t[k:].mean() if len(t)>k+8 else None
    if kind=='min20': s=np.sort(t); return s[:max(1,len(s)//5)].mean()
    if kind=='max80': s=np.sort(t); return s[len(s)//5:].mean()
    if kind=='med': return np.median(t)
def table(id6, v, kind):
    S=student(id6)[v]; ids=[]; y=[]; X=[]
    for k,d in S.items():
        f=feat(d,kind)
        if f is None: continue
        row=[]
        for m in names:
            dd=R[m][v].get(k); g=feat(dd,kind) if dd is not None else None
            if g is None: row=None; break
            row.append(g)
        if row is None: continue
        ids.append(k); y.append(f); X.append(row)
    return ids, np.array(y), np.array(X)
def cells(ids, e, stat='mean'):
    tch=np.array([k.split(':')[1] for k in ids]); cap=np.array([k.split(':',2)[2].split('-')[0] for k in ids])
    M=np.full((4,8),np.nan)
    for i,c in enumerate(CAPS):
        for j,t in enumerate(TEACHERS):
            s=e[(tch==t)&(cap==c)]
            if len(s)>=3: M[i,j]=s.mean() if stat=='mean' else s.mean()/(s.std(ddof=1)/np.sqrt(len(s)))
    return M
def dc(M): return M-np.nanmean(M,1,keepdims=True)-np.nanmean(M,0,keepdims=True)+np.nanmean(M)
def rz(M): med=np.nanmedian(M); return (M-med)/(1.4826*np.nanmedian(np.abs(M-med)))
def est(id6, v, kind, method):
    ids,y,X=table(id6,v,kind)
    grp=np.array([k.split(':',2)[2] for k in ids])
    if method=='mean': e=y-X.mean(1)
    elif method=='ridge':
        e=np.zeros_like(y)
        for tr,te in GroupKFold(6).split(X,y,grp): e[te]=y[te]-Ridge(alpha=1.0).fit(X[tr],y[tr]).predict(X[te])
    elif method=='ridge_pp':  # ridge then subtract per-prompt mean over teachers
        e=np.zeros_like(y)
        for tr,te in GroupKFold(6).split(X,y,grp): e[te]=y[te]-Ridge(alpha=1.0).fit(X[tr],y[tr]).predict(X[te])
        for g in set(grp): e[grp==g]-=e[grp==g].mean()
    elif method=='raw': e=y
    return ids,e
if __name__=='__main__':
    import sys
    res={}
    for kind in ['mean','first16','first32','first64','skip32','min20','max80']:
        for method in ['raw','mean','ridge','ridge_pp']:
            for post in ['dc','rz','t']:
                aucs=[]; ys=[]; zs=[]; ctl=[]
                for s in PUB:
                    K=key(s); Ms=[]
                    for v in ('flat','c'):
                        ids,e=est(s,v,kind,method)
                        M=cells(ids,e,'t' if post=='t' else 'mean')
                        Ms.append(dc(M) if post=='dc' else rz(dc(M)) if post=='rz' else M)
                    Z=np.nanmean(Ms,0); ok=~np.isnan(Z)
                    if K.sum()>0:
                        aucs.append(roc_auc_score(K[ok],Z[ok])); ys.extend(K[ok]); zs.extend(Z[ok])
                    else: ctl.append(np.nanmax(Z))
                res[(kind,method,post)]=(np.mean(aucs), roc_auc_score(ys,zs), aucs, ctl)
                print(f'{kind:8s} {method:9s} {post:3s} meanAUC {np.mean(aucs):.3f} pooled {roc_auc_score(ys,zs):.3f} per-student', ' '.join(f'{a:.2f}' for a in aucs), 'ctl max', ' '.join(f'{c:.2f}' for c in ctl))
