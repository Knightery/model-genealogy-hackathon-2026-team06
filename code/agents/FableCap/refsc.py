"""Reference-panel synthetic control: student's per-text log-prob regressed on unrelated public models; residual per cell."""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'/home/ubuntu/studies/weight-genealogy-20261205/agents/FableCap')
from fc import *
import lpcache
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
_R={}
def refs():
    if not _R: _R.update(lpcache.load('R'))
    return _R
def table(d,variant='flat',mode='all'):
    out={}
    for k,v in d.get(variant,{}).items():
        if mode=='all' and v[1]>=8: out[k]=v[0]/v[1]
        elif mode=='first' and v[3]>=8: out[k]=v[2]/v[3]
        elif mode=='rest' and v[1]-v[3]>=8 and v[4]==v[1]: out[k]=(v[0]-v[2])/(v[1]-v[3])
    return out
def sc(sd,variant='flat',mode='all',alpha=1.0,exclude=()):
    R=refs(); names=[m for m in R if m not in exclude]
    ys=table(sd,variant,mode); rt={m:table(R[m],variant,mode) for m in names}
    ids=[k for k in ys if all(k in rt[m] for m in names)]
    y=np.array([ys[k] for k in ids]); X=np.array([[rt[m][k] for m in names] for k in ids])
    tch=np.array([k.split(':')[1] for k in ids]); pid=np.array([k.split(':',2)[2] for k in ids]); cap=np.array([p.split('-')[0] for p in pid])
    yhat=np.zeros_like(y)
    for tr,te in GroupKFold(6).split(X,y,pid):
        mu=X[tr].mean(0); sdv=X[tr].std(0)
        yhat[te]=Ridge(alpha=alpha*len(tr)/100).fit((X[tr]-mu)/sdv,y[tr]).predict((X[te]-mu)/sdv)
    e=y-yhat
    M=np.full((4,8),np.nan); T=np.full((4,8),np.nan); N=np.zeros((4,8))
    for j,t in enumerate(TEACH):
        for i,c in enumerate(CAPS):
            s=e[(tch==t)&(cap==c)]
            if len(s)>=5: M[i,j]=s.mean(); T[i,j]=s.mean()/(s.std(ddof=1)/np.sqrt(len(s))); N[i,j]=len(s)
    r2=1-(e**2).sum()/((y-y.mean())**2).sum()
    return dict(M=M,T=T,r2=r2,e=e,tch=tch,cap=cap,pid=pid,y=y,yhat=yhat)
if __name__=='__main__':
    keys=load_keys(); fam=load_fam(); S=lpcache.load('S')
    np.set_printoptions(precision=2,suppress=True,linewidth=200)
    for s in sorted(S, key=lambda s:(fam.get(s,('zz','zz'))[1], fam.get(s,('zz',))[0])):
        if s not in fam: continue
        if fam[s][1]!='public' and '--all' not in sys.argv: continue
        r=sc(S[s])
        tr=[f'{c[:1] if c!="agentic" else "A"}/{t}' for (c,t),v in keys.get(s,{}).items() if v>0] if s in keys else 'PRIVATE'
        print('=====',s,fam[s][:2],'true:',tr,'r2=%.3f'%r['r2'])
        print('   ', ' '.join(f'{t[:6]:>6}' for t in TEACH))
        for i,c in enumerate(CAPS):
            print(f'  {c[:4]:4}',' '.join(f'{v:6.2f}' for v in r['M'][i]),'   t:',' '.join(f'{v:5.1f}' for v in r['T'][i]))
