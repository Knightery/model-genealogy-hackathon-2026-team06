"""Out-of-layer NNLS reconstruction of hub deltas from the other hub's first steps."""
import argparse,itertools,json
import numpy as np
from geometry import ROOT,OUT,load_geometry


def fit(g,u,cols,sign):
    # Exhaust all 16 active sets: a feasible restricted OLS minimiser attaining the best loss is NNLS.
    A=g[np.ix_(cols,cols)]*np.outer(sign,sign); b=g[u,cols]*sign; best=np.zeros(len(cols)); best_loss=0.
    for mask in itertools.product([False,True],repeat=len(cols)):
        ix=np.flatnonzero(mask); x=np.zeros(len(cols)); x[ix]=np.linalg.lstsq(A[np.ix_(ix,ix)],b[ix],rcond=1e-10)[0]
        loss=x@A@x-2*b@x
        if min(x)>=-1e-10 and loss<best_loss: best=x; best_loss=loss
    return best*sign


def explained(g,u,cols,x):
    return (2*x@g[u,cols]-x@g[np.ix_(cols,cols)]@x)/g[u,u]


def run(strict=False):
    d=load_geometry(full=True,strict=strict); z=np.load(ROOT/'results/Superpose/g12_gram.npz'); ids=list(z['ckpts']); E=d['edges']; ey=np.eye(len(ids)); B=np.stack([ey[ids.index(c)]-ey[ids.index(p)] for p,c in E]); layer=z['layer']; mat=np.isin(z['module'],['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])&z['has_control']; g=B@z['gram'][mat]@B.T; layer=layer[mat]; n=len(E); rows=[]
    for u in np.where(d['depth']==1)[0]:
        cols=np.flatnonzero((d['hub']!=u)&(d['depth']==2)); assert len(cols)==4
        def cv(sign):
            held=0.; denom=0.; wins=0
            for k in range(4):
                sel=(layer//12==k); test=g[sel].sum(axis=0); train=g[~sel].sum(axis=0); x=fit(train,u,cols,sign); val=explained(test,u,cols,x); wins+=int(val>0); held+=val*test[u,u];denom+=test[u,u]
            return held/denom,wins
        values=[cv(np.array(s)) for s in itertools.product([-1.,1.],repeat=4)]; r,w=values[-1]; x=fit(g.sum(axis=0),u,cols,np.ones(4))
        rows.append(dict(hub=E[u][1],template_children=[E[j][1] for j in cols],full_fit_weights=x.tolist(),R2_in_sample=explained(g.sum(axis=0),u,cols,x),R2_crossfit=r,quartiles_better_than_zero=w,n_quartiles=4,sign_controls_at_least_as_good=sum(int(v[0]>=r-1e-12) for v in values),n_sign_controls=len(values)))
    # Same measured Gram, planted positive mixture in place of the target, no noise.
    u=0; cols=np.flatnonzero((d['hub']!=u)&(d['depth']==2)); x0=np.array([1.,0.,.5,2.]); train=g[layer<36].sum(axis=0); test=g[layer>=36].sum(axis=0)
    for b in [train,test]: b[u,cols]=b[cols,u]=x0@b[np.ix_(cols,cols)]; b[u,u]=x0@b[np.ix_(cols,cols)]@x0
    x=fit(train,u,cols,np.ones(4)); return dict(n_tensors=int(sum(mat)),rows=rows,planted_weights=x0.tolist(),recovered_weights=x.tolist(),planted_heldout_R2=explained(test,u,cols,x))

if __name__=='__main__':
    result={k:run(strict=v) for k,v in [('full',False),('strict',True)]}; (OUT/'additivity.json').write_text(json.dumps(result,indent=1)+'\n');print(json.dumps(result))
