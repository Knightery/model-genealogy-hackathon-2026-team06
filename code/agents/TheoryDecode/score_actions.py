"""Probability-only Bayes actions for max-aggregated, teacher-weighted Brier loss.
Offline: no API, no merge, no submission. Use only for an affine branch with fixed weights.
"""
import numpy as np,json
from geometry import ROOT,OUT

R=20/3

def brier_action(p,u):
    j=np.argmax(p,axis=-1); q=p.copy(); top=p.max(axis=-1); val=(top+R*u)/(1+R); np.put_along_axis(q,j[...,None],val[...,None],axis=-1);return q

def risk(p,u,q):
    return (p*(1-q)**2+(1-p)*q**2).sum(axis=-1)+R*(u*(1-q.max(axis=-1))**2+(1-u)*q.max(axis=-1)**2)

def main():
    z=np.load(OUT/'g12_joint_draws.npz'); x=z['dose_Mtok']>0; p=x.mean(axis=0);u=x.any(axis=-1).mean(axis=0); q=brier_action(p,u); f0=risk(p,u,p); f1=risk(p,u,q)
    obj={k:{c:{t:float(q[i,j,kc]) for j,t in enumerate(z['teacher'])} for kc,c in enumerate(z['capability'])} for i,k in enumerate(z['student'])}
    (OUT/'g12_brier_probability_action.json').write_text(json.dumps(obj,indent=1)+'\n'); rows={k:{t:float(u[i,j]) for j,t in enumerate(z['teacher'])} for i,k in enumerate(z['student'])}; (OUT/'g12_teacher_union.json').write_text(json.dumps(rows,indent=1)+'\n')
    # Planted correlated labels: two mutually exclusive capabilities each with probability 1/2.
    t=np.array([.5,.5,0.,0.]); tau=1.; qa=brier_action(t,tau); tq0=risk(t,tau,t); tq1=risk(t,tau,qa)
    # Real API controlled negative: cost of a second 0.5 on the same absent teacher, on the same all-nine dry-run split.
    logs=[json.loads(l) for l in (ROOT/'results/Scorer/dryruns.jsonl').read_text().splitlines()]; by={r['tag']:r for r in logs}; student=next(k for k in by['tagg_R1']['request'] if 'f1321c' in k)
    score=lambda t:by[t]['response']['public_student_scores'][student]; cost=(100-score('p_sweep_1.0'))/(1+R); predicted=score('p_sweep_0.5')-.25*cost
    out=dict(real_probe=dict(null_one_half=score('p_sweep_0.5'),predicted_two_halves=predicted,actual_two_halves=score('tagg_R1')),plant=dict(marginals=t.tolist(),union=tau,action=qa.tolist(),risk_marginals=tq0,risk_action=tq1),g12=dict(student_teacher_blocks=int(u.size),strictly_improved=int((f1<f0-1e-10).sum()),worse=int((f1>f0+1e-10).sum()),mean_risk_before=float(f0.mean()),mean_risk_after=float(f1.mean())),assumptions='affine segment, common fixed slope, max teacher aggregation, r=20/3; excludes amount loss')
    (OUT/'score_action_check.json').write_text(json.dumps(out,indent=1)+'\n');print(json.dumps(out))

if __name__=='__main__':main()
