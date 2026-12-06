"""Exact teacher-block Bayes decision on a finite action menu under the inferred affine loss.
Pass true default RPS for each positive dose to compare scalar and amount actions.
Finite-menu optimality does not imply continuous-global or non-affine split-score optimality.
"""
import itertools,json
import numpy as np
from scipy.special import ndtr
from geometry import OUT,ROOT

EDGES=6.25*2**np.arange(9); R=20/3; L=2/27


def menu_view(action):
    if not isinstance(action,tuple):return float(action),None
    m,v=action
    if m<=0:return 0.,None
    if v==0:return 1.,(m<=EDGES).astype(float)
    return ndtr(m/np.sqrt(v)),ndtr((EDGES-m)/np.sqrt(v))


def envelope(samples,weights,actions,default_rps):
    w=np.asarray(weights,dtype=float);w/=w.sum(); y=np.asarray(samples); pos=y>0;p=w@pos;u=w@pos.any(axis=1); C=[];probs=[]; menu=sorted(actions,key=lambda a:menu_view(a)[0])
    for a in menu:
        q,F=menu_view(a); probs.append(q)
        if F is None: loss=np.array([[default_rps[float(t)] if t>0 else 0. for t in row] for row in y])
        else: loss=pos*np.square(F-(y[:,:,None]<=EDGES)).sum(axis=-1)
        C.append((q-p)**2+L*(w@loss))
    C=np.array(C).T;probs=np.array(probs); hs=np.unique(probs); best=None
    for h in hs:
        allow=np.flatnonzero(probs<=h);eq=np.flatnonzero(probs==h);other=allow[C[:,allow].argmin(axis=1)]
        for j in range(y.shape[1]):
            sel=other.copy();sel[j]=eq[C[j,eq].argmin()];v=R*(h-u)**2+C[np.arange(len(p)),sel].sum()
            if best is None or v<best[0]: best=(v,sel)
    return [menu[i] for i in best[1]],float(best[0]),C,probs,float(u)


def main():
    z=np.load(OUT/'g12_joint_draws.npz'); y=z['dose_Mtok']; pos=y>0; cnt=pos.sum(axis=0); H=np.stack([np.divide((pos&(y<=t)).sum(axis=0),cnt,out=np.zeros(cnt.shape),where=cnt>0) for t in EDGES],axis=-1)
    np.savez_compressed(OUT/'g12_score_targets.npz',teacher=z['teacher'],student=z['student'],capability=z['capability'],thresholds_Mtok=EDGES,p=cnt/len(y),union_p=pos.any(axis=-1).mean(axis=0),conditional_positive_cdf=H)
    # Only use positive amounts whose fallback RPS was actually measured by Scorer. Four capabilities.
    ys=np.array([[50,0,0,0],[0,100,0,0],[250,100,0,0]],float);w=np.array([.5,.35,.15]);menu=[0.,.5,.8,1.,(50.,0.),(100.,0.),(75.,2500.)];q,v,C,ps,u=envelope(ys,w,menu,{50.:.8501,100.:.4363,250.:.9361}); brute=min(R*(max(ps[list(ix)])-u)**2+sum(C[i,j] for i,j in enumerate(ix)) for ix in itertools.product(range(len(menu)),repeat=4)); assert abs(brute-v)<1e-12
    # One positive deterministic real dose, forecast 100 vs 50: exactly one threshold error.
    records={r['tag']:r for r in map(json.loads,(ROOT/'results/Scorer/dryruns.jsonl').read_text().splitlines())};sr=records['amt_m2x_v0']['response']['public_student_scores'];fc=next(k for k in sr if 'fc7a68' in k);f13=next(k for k in sr if 'f1321c' in k);unit=(100-records['p_sweep_1.0']['response']['public_student_scores'][f13])/(1+R);real_pred=100-unit*L
    result=dict(plant_actions=q,grid_size=len(menu)**4,profile_loss=v,exhaustive_loss=brute,real_forecast='fc7a68 known 50M, doubled positive point prediction in one cell, other cells correct',display_score_predicted=real_pred,display_score_measured=sr[fc]);(OUT/'forecast_check.json').write_text(json.dumps(result,indent=1)+'\n');print(result)

if __name__=='__main__':main()
