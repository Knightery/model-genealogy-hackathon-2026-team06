import json, numpy as np
from scipy.optimize import least_squares
rows=[json.loads(l) for l in open('../../results/Scorer/dryruns.jsonl')]
runs=[r for r in rows if r['status']==200 and (r['tag'].startswith('agg_allzero') or r['tag']=='allzero_all9' or r['tag']=='curl_allzero_f1321c')]
names=['fc7a68','d3b383','378bfb','d0f25b','5ea7dc','397bf0','fe289b']
def sh(k): return k.split('/')[1][:6]
def mp(L,R,Lmax): return np.where(L<=R, 100-50*L/R, 50-50*(L-R)/(Lmax-R))
def resid(x, dedupe):
    L=dict(zip(names,[1.0]+list(x[:6]))); L['f1321c']=0; L['1332fa']=0; Lmax=x[6]
    out=[]
    for r in runs:
        ss={sh(k):v for k,v in r['response']['public_student_scores'].items()}
        mem=list(ss)
        if dedupe and '397bf0' in mem and '5ea7dc' in mem: memR=[m for m in mem if m!='397bf0']
        else: memR=mem
        R=np.mean([L[m] for m in memR])
        if R==0: continue
        for m,v in ss.items(): out.append(mp(L[m],R,Lmax)-v)
    return np.array(out)
for dd in [False,True]:
    f=least_squares(lambda x:resid(x,dd), x0=[1,2.3,2.3,2.1,2.1,2.1,9.8])
    print('dedupe',dd,'rms',np.sqrt(np.mean(f.fun**2)),'max',np.abs(f.fun).max(), dict(zip(names[1:]+['Lmax'],np.round(f.x,4))))

types=names+['zero']
def resid2(x):
    L=dict(zip(names,[1.0]+list(x[:6]))); L['f1321c']=0; L['1332fa']=0
    M=dict(zip(types,x[6:14])); M['f1321c']=M['zero']; M['1332fa']=M['zero']
    out=[]
    for r in runs:
        ss={sh(k):v for k,v in r['response']['public_student_scores'].items()}
        mem=list(ss)
        R=np.mean([L[m] for m in mem]); Mx=np.mean([M[m] for m in mem])
        if R==0: continue
        for m,v in ss.items(): out.append(mp(L[m],R,Mx)-v)
    return np.array(out)
f=least_squares(resid2, x0=[1,2.3,2.3,2.1,2.1,2.1]+[9.8]*8)
print('per-student Lmax: rms',np.sqrt(np.mean(f.fun**2)),'max',np.abs(f.fun).max()); print(dict(zip(names[1:]+['M_'+t for t in types],np.round(f.x,4))))
