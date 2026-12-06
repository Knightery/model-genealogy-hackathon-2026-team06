"""Proxy for 'answer mass leaks but ranking stays' (arXiv 2610.03940): per-text features that depend on rank more than on
mass, computable from stored token log-probs: share of tokens with p > 0.5 (necessarily top-1), p > 0.9, p > 0.1, median
token log-prob, mean of clipped log-prob (floor -3). Same ridge + per-prompt centring + cell t as sc1. Public only."""
import sc1
from sc1 import *
def feat(d, kind):
    t=d['tok']
    if len(t)<8: return None
    if kind=='mean': return t.mean()
    if kind=='med': return float(np.median(t))
    if kind=='frac50': return float((t>np.log(0.5)).mean())
    if kind=='frac90': return float((t>np.log(0.9)).mean())
    if kind=='frac10': return float((t>np.log(0.1)).mean())
    if kind=='clip3': return float(np.maximum(t,-3).mean())
    if kind=='clip1': return float(np.maximum(t,-1).mean())
sc1.feat=feat
for kind in ['mean','med','frac50','frac90','frac10','clip3','clip1']:
    aucs=[]; ys=[]; zs=[]; hid=[]
    for s in PUB:
        K=key(s)
        if K.sum()==0: continue
        Ms=[]
        for v in ('flat','c'):
            ids,e=sc1.est(s,v,kind,'ridge_pp'); Ms.append(sc1.cells(ids,e,'t'))
        Z=np.nanmean(Ms,0); ok=~np.isnan(Z); aucs.append(roc_auc_score(K[ok],Z[ok])); ys.extend(K[ok]); zs.extend(Z[ok])
        order=np.argsort(-np.where(ok,Z,-1e9).ravel()); rank={i:r+1 for r,i in enumerate(order)}
        hid.append(s+':'+','.join(str(rank[i*8+j]) for i in range(4) for j in range(8) if K[i,j]))
    print(f'{kind:7s} pooled {roc_auc_score(ys,zs):.3f} per-student',' '.join(f'{a:.2f}' for a in aucs),'| true-cell ranks',' '.join(hid))
