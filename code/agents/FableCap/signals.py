"""Per-student signals, each computed from that student's own files only (plus teacher text / unrelated reference models)."""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'/home/ubuntu/studies/weight-genealogy-20261205/agents/FableCap')
from fc import *
import lpcache, harness as H
def style_tables():
    df=pd.read_pickle(P+'/results/FableCap/style_samples.pkl'); out={}
    cols=[f'p_{t}' for t in TEACH]
    for s,g in df.groupby('student'):
        g=g[g.cap.isin(CAPS)]
        S=g.groupby('cap')[cols].mean().reindex(list(CAPS)).values
        top=np.array([np.bincount(g[g.cap==c][cols+['p_other']].values.argmax(1),minlength=9)[:8]/max(1,(g.cap==c).sum()) for c in CAPS])
        oth=g.groupby('cap').p_other.mean().reindex(list(CAPS)).values
        # standard error of each cell mean over prompts (samples of one prompt averaged first)
        pm=g.groupby(['cap','pid'])[cols].mean()
        se=np.array([pm.loc[c].std(ddof=1).values/np.sqrt(len(pm.loc[c])) for c in CAPS])
        out[s]=dict(S=S,top=top,other=oth,se=se,nseed=g.tag.nunique())
    return out
def rollback_z():
    S=lpcache.load('S'); B=lpcache.load('B'); out={}
    for s in B:
        if s not in S: continue
        g={}
        for k,v in S[s].get('flat',{}).items():
            r=B[s].get('flat',{}).get(k)
            if r and v[1]>=8 and r[1]==v[1]:
                _,t,p=k.split(':',2); g.setdefault((p.split('-')[0],t),[]).append((v[0]-r[0])/v[1])
        G=np.array([[np.mean(g[(c,t)]) if (c,t) in g else np.nan for t in TEACH] for c in CAPS])
        D=G-np.nanmean(G,1,keepdims=True)-np.nanmean(G,0,keepdims=True)+np.nanmean(G)
        med=np.nanmedian(D); mad=1.4826*np.nanmedian(np.abs(D-med))
        out[s]=(D-med)/mad
    return out
def all_signals():
    st=style_tables(); rb=rollback_z(); out={}
    for s,(fam,sp,sid) in H.FAMOF.items():
        if sp not in ('public','private') or s not in st: continue
        out[s]=dict(st[s],fam=fam,split=sp,rb=rb.get(s))
    return out
if __name__=='__main__':
    sg=all_signals(); print(len(sg))
    for s,z in rollback_z().items():
        idx=np.argsort(-z,axis=None)[:3]
        print(s,[(CAPS[i],TEACH[j],round(z[i,j],2)) for i,j in zip(*np.unravel_index(idx,z.shape))])
