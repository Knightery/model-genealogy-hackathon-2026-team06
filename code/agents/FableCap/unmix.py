"""Explain-away of style neighbours: a student's reference-panel residual table (4x8, FableUnmask cells_v*.json) as a
non-negative mixture of teacher profiles measured on UNRELATED public models.
Profile of source s = gain on every (capability, source2) held-out text after a LoRA on s's text, on a reference model
(results/LoraSelf/refgain_<name>.json, key `cross`); mean over reference models. Generic profile = mean over the five
never-used outside sources. No student other than the one being scored enters."""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'/home/ubuntu/studies/weight-genealogy-20261205/agents/FableCap')
from fc import *
from scipy.optimize import nnls
LS=P+'/results/LoraSelf'
def transfer(attn=None):
    """-> dict source -> 4x8 gain on teacher cells, list of reference names used. attn None = pool both configs."""
    out={}; names=[]
    for f in sorted(glob.glob(LS+'/refgain_*.json')):
        if attn is not None and f.endswith('_attn.json')!=attn: continue
        try: r=json.load(open(f))
        except Exception: continue
        if 'cross' not in r: continue
        S=r['sources']; X=r['cross']; names.append(os.path.basename(f)[8:-5])
        for s in X:
            A=np.array([[X[s][t][c]-S[t][c]['lp0'] for t in TEACH] for c in CAPS])
            out.setdefault(s,[]).append(A)
    return {s:np.mean(v,0) for s,v in out.items()},names
def design(Tr,self_scale=1.0):
    """columns: generic (mean of outside-source profiles), then 8 teachers; each profile centred over the 32 cells."""
    O=[s for s in Tr if s.startswith('o_')]
    g0=np.mean([Tr[o] for o in O],0)
    cols=[g0]+[Tr[t] for t in TEACH]
    X=np.stack([c.ravel() for c in cols],1)
    return X
def unmix(M,X,drop=None):
    """M 4x8 residual -> beta (generic + 8), rss; non-negative least squares on centred columns."""
    y=M.ravel(); ok=~np.isnan(y)
    Xc=X[ok]-X[ok].mean(0,keepdims=True); yc=y[ok]-y[ok].mean()
    sc=Xc.std(0); Xn=Xc/sc
    keep=[k for k in range(X.shape[1]) if k!=drop]
    b=np.zeros(X.shape[1]); bb,rn=nnls(Xn[:,keep],yc); b[keep]=bb
    return b,rn**2,len(yc)
def evidence(M,X):
    """per teacher: beta and F-like statistic = (rss without teacher - rss full) / (rss full / dof)."""
    b,rss,n=unmix(M,X); dof=max(1,n-1-(b>0).sum())
    F=np.zeros(8)
    for j in range(8):
        if b[j+1]<=0: continue
        _,r0,_=unmix(M,X,drop=j+1); F[j]=(r0-rss)/(rss/dof)
    return dict(beta=b[1:],generic=b[0],F=F,rss=rss)
if __name__=='__main__':
    import harness as H, signals
    from sklearn.metrics import roc_auc_score
    np.set_printoptions(precision=2,suppress=True,linewidth=220)
    Tr,names=transfer(); print('reference models with cross table:',names)
    if not Tr: sys.exit()
    X=design(Tr)
    print('teacher->teacher transfer (mean over caps; row = trained on, col = evaluated):')
    print(np.array([[Tr[t][:,j].mean() for j in range(8)] for t in TEACH]))
    ver=sorted(glob.glob(P+'/results/FableUnmask/cells_v*.json'))[0 if '--v0' in sys.argv else -1]
    d=json.load(open(ver)); sg=signals.all_signals(); print('residuals from',ver)
    ys=[];fs=[];rs=[];vs=[]
    order=H.PUB+([s for s in H.PRIV if s in d] if '--all' in sys.argv else [])
    for s in order:
        if s not in d: continue
        M=np.array(d[s]['resid']); ev=evidence(M,X); vis=sg[s]['S'].max(0)>=0.3
        if s in H.PUB:
            k=H.key_truth(s); yt=np.array([float(any(k[c].get(t,0)>0 for c in CAPS)) for t in TEACH])
            ys+=list(yt); fs+=list(ev['F']); rs+=list(M.max(0)); vs+=list(vis); tr=[t for t,y in zip(TEACH,yt) if y]
        else: tr='PRIVATE'
        print(s,H.FAMOF[s][0],'true',tr,'visible',[t for t,v in zip(TEACH,vis) if v],'| generic %.2f F:'%ev['generic'],' '.join(f'{t[:5]}:{f:.1f}' for t,f in zip(TEACH,ev['F']) if f>0))
    ys,fs,rs,vs=map(np.array,(ys,fs,rs,vs))
    print('pooled public teacher AUC: unmix F %.3f, raw column max %.3f | non-visible only: F %.3f raw %.3f'%(roc_auc_score(ys,fs),roc_auc_score(ys,rs),roc_auc_score(ys[~vs],fs[~vs]),roc_auc_score(ys[~vs],rs[~vs])))
