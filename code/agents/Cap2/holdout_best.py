"""Second, labelled holdout row: the code path of the current best rule (agents/Cap2/rule_c2.py with constants fitted on
the nine public students, results/Cap2/constants_<definition>.json from `cand2.py constants`) on checkpoints outside the
43, one at a time.
The feature files are read by the FROZEN loader agents/FableCap/frozen_v9/predict.features (imported, not edited), so both
rows see exactly the same ingredients; only the rule and its constants differ. For Gemma-12B the v10 / v11 / v12 steps
read nothing (stage counts and capability files exist for Llama-70B and gpt-oss only), so the two rows should coincide.
No answer key is read and nothing is scored here (rule_c2 imports FableCap's harness module, which imports the score
model and reads keys only inside key_truth(); neither is called).

usage: holdout_best.py CONSTANTS.json OUT.json FROZEN_OUT.json ID6 [ID6 ...] [--nogain]
       (prints the largest absolute difference to the frozen row; --nogain switches the LoRA gain ingredient off)"""
import sys, json, numpy as np
P='/home/ubuntu/studies/weight-genealogy-20261205'
sys.path.insert(0,P+'/agents/Cap2'); sys.path.insert(0,P+'/agents/FableCap/frozen_v9')
import predict as FP                 # frozen feature loader (its own `rule` module is the frozen rule)
import rule_c2
A=[a for a in sys.argv[1:] if a!='--nogain']
if '--nogain' in sys.argv: FP.cap_table=lambda id6: None
C=json.load(open(A[0])); K=dict(C['K'])
K['zone']=tuple(K['zone']) if K.get('zone') else None
for k in ('capset_fam','closure_fam'): K[k]=tuple(K.get(k) or ())
for k in ('fu_info','fu_mask'):
    if K.get(k) is not None: K[k]=np.array(K[k],float)
out={}
for s in A[3:]:
    sig,have=FP.features(s); sig['fam']=FP.FAM.get(s,(None,None))[0]
    M,Q=rule_c2.predict(sig,K); e={}
    for j,t in enumerate(FP.TEACH):
        if Q[j]<=0 and M[:,j].max()<=0: continue
        for c,x in zip(FP.CAPS,FP._bayes(M[:,j],Q[j])):
            if x>1e-6: e.setdefault(c,{})[t]=round(float(x),6)
    out['henryac/'+FP.FAM.get(s,(None,s))[1]]=e
    print(s,sig['fam'],'ingredients:',', '.join(have) or 'NONE')
json.dump(out,open(A[1],'w'))
ref=json.load(open(A[2]))
d=max([abs(out.get(s,{}).get(c,{}).get(t,0)-ref.get(s,{}).get(c,{}).get(t,0)) for s in set(out)|set(ref) for c in FP.CAPS for t in FP.TEACH] or [0])
print(f"{C['tag']} code path against the frozen row {A[2]}: students {len(out)} / {len(ref)}, largest absolute difference {d}")
