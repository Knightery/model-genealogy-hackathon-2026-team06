"""Explain-away of style neighbours (teacher level). Specific profile of teacher t = gain on every teacher cell after a LoRA
on t's text on an UNRELATED public model, minus the mean of that gain over the 13 trained sources (the generic part).
A student's reference-panel residual table (32 cells, centred) is fitted by non-negative least squares on the profiles of the
six reasoning teachers (maverick and large3 have no reasoning text: their profile is the format contrast, they are left out as
regressors). F_t = (RSS without t - RSS) / (RSS / dof)."""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'/home/ubuntu/studies/weight-genealogy-20261205/agents/FableCap')
from fc import *; import unmix
from scipy.optimize import nnls
COLS=[t for t in TEACH if t not in ('maverick','large3')]
def profiles(attn=None):
    Tr,names=unmix.transfer(attn)
    if not Tr: return None,names
    G=np.mean([Tr[s] for s in Tr],0)
    return {t:Tr[t]-G for t in TEACH},names
def F_table(M,Sp,cols=COLS):
    X=np.stack([Sp[t].ravel() for t in cols],1); y=M.ravel(); ok=~np.isnan(y)
    Xc=X[ok]-X[ok].mean(0); Xn=Xc/Xc.std(0); yc=y[ok]-y[ok].mean()
    b,rn=nnls(Xn,yc); rss=rn**2; dof=max(1,ok.sum()-1-(b>0).sum()); F={t:0.0 for t in TEACH}
    for k,t in enumerate(cols):
        if b[k]>0:
            keep=[q for q in range(len(cols)) if q!=k]; _,r0=nnls(Xn[:,keep],yc); F[t]=float((r0**2-rss)/(rss/dof))
    return np.array([F[t] for t in TEACH]),1-rss/(yc**2).sum()
if __name__=='__main__':
    import harness as H, signals
    np.set_printoptions(precision=1,suppress=True,linewidth=220)
    sg=signals.all_signals(); d=json.load(open(sorted(glob.glob(P+'/results/FableUnmask/cells_v*.json'))[0]))
    for attn in (None,True,False):
        Sp,names=profiles(attn)
        if Sp is None: continue
        print('=== reference LoRA profiles:',names)
        for s in H.PUB+[x for x in H.PRIV if x in d]:
            if s not in d: continue
            F,r2=F_table(np.array(d[s]['resid']),Sp); vis=sg[s]['S'].max(0)>=0.3
            tr=[t for t in TEACH if any(H.key_truth(s)[c].get(t,0)>0 for c in CAPS)] if s in H.PUB else 'PRIVATE'
            print(f'{s} {H.FAMOF[s][0]:3} r2 {r2:.2f} vis {[t for t,v in zip(TEACH,vis) if v]} F:',' '.join(f'{t}:{f:.1f}' for t,f in zip(TEACH,F) if f>0),'| true',tr)
