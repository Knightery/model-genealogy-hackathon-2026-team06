"""Scoring harness: public score on any subset (public keys only), private offline via GLMPOC/score.py (read once per finished candidate)."""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'/home/ubuntu/studies/weight-genealogy-20261205/agents/FableCap')
from fc import *
import scoremodel as sm
FAMOF=load_fam()
TL=list(TEACH)
_K={}
def key_truth(s6):
    if s6 not in _K:
        sid=FAMOF[s6][2]; k=json.load(open(f'{P}/data/keys/{sid}.json'))['token_ground_truth']
        _K[s6]={c:{t:float(d) for t,d in k.get(c,{}).items() if t in TL} for c in CAPS}
    return _K[s6]
PUB=sorted(s for s,(f,sp,_) in FAMOF.items() if sp=='public')
PRIV=sorted(s for s,(f,sp,_) in FAMOF.items() if sp=='private')
def full(s6): return 'henryac/'+FAMOF[s6][2]
def pub_losses(sub,sids=None):
    sids=sids or PUB
    L={s:sm.student_loss(sub.get(full(s),{}),key_truth(s),TL) for s in sids}
    L0={s:sm.student_loss({},key_truth(s),TL) for s in sids}
    return L,L0
def pub_score(sub,sids=None):
    sids=sids or PUB
    w=sm.weights(sids,lambda s:sm.FAMILY_GROUP[FAMOF[s][0]])
    L,L0=pub_losses(sub,sids)
    return sm.split_score(L,L0,w)
def pub_by_student(sub):
    L,L0=pub_losses(sub); return {s:(round(L[s],4),round(L0[s],4)) for s in PUB}
def private_report(sub):
    import score as sc
    r=sc.score(sub); c=sc.cell_counts(sub)
    return dict(public=round(r['public'],2),private=round(r['private'],2),fam=r['private_by_family'],pubfam=r['public_by_family'],
                T=c['teachers'],C=c['cells'])
def bayes(m,q):
    m=np.clip(np.asarray(m,float),0,1); q=max(q,m.max()); top=int(m.argmax())
    v=m.copy(); v[top]=(20*q+3*m[top])/23
    return v
def to_entry(M,Q):
    """M 4x8 cell marginals, Q (8,) teacher presence -> submission entry via the Bayes action."""
    e={}
    for j,t in enumerate(TL):
        if Q[j]<=0 and M[:,j].max()<=0: continue
        for c,x in zip(CAPS,bayes(M[:,j],Q[j])):
            if x>1e-6: e.setdefault(c,{})[t]=round(float(x),6)
    return e
