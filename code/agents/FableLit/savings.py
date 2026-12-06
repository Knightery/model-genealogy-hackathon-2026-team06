from load import *
import json
from sklearn.metrics import roc_auc_score
np.set_printoptions(precision=2, suppress=True, linewidth=200)
OUT=['o_dsflash','o_haiku','o_hydrogen','o_kimi','o_luna']
def tab(id6):
    d=json.load(open(f'{P}/results/LoraSelf/gain_{id6}.json'))['sources']
    g=lambda s,k: np.array([d[s][c][k] for c in CAPS])
    T={k: np.array([g(t,k) for t in TEACHERS]).T for k in ('lp0','lp1','lp2')}   # 4x8
    O={k: np.array([g(t,k) for t in OUT]).T for k in ('lp0','lp1','lp2')}       # 4x5
    return T,O
def resid(T,O,which='lp2',capfe=True):
    """gain residual given starting lp, model fitted on the 20 outside-source cells only (never seen by the student)."""
    gT=T[which]-T['lp0']; gO=O[which]-O['lp0']
    X=lambda lp0: np.column_stack([np.ones(lp0.size), lp0.ravel()]+([np.repeat(np.eye(4)[:,1:],lp0.shape[1],0).reshape(lp0.size,3)] if capfe else []))
    b,*_=np.linalg.lstsq(X(O['lp0']), gO.ravel(), rcond=None)
    rO=gO.ravel()-X(O['lp0'])@b; rT=(gT.ravel()-X(T['lp0'])@b).reshape(4,8)
    return rT/ rO.std(ddof=len(b)), gT
for id6 in ['378bfb','d0f25b','5ea7dc','1332fa']:
    T,O=tab(id6); K=key(id6)
    print('==',id6,'true cells:',[(CAPS[i],TEACHERS[j]) for i in range(4) for j in range(8) if K[i,j]])
    for which in ('lp1','lp2'):
        for capfe in (False,True):
            Z,g=resid(T,O,which,capfe)
            auc=roc_auc_score(K.ravel(),Z.ravel()) if K.sum() else float('nan')
            aucraw=roc_auc_score(K.ravel(),g.ravel()) if K.sum() else float('nan')
            order=np.argsort(-Z.ravel()); rank={ (CAPS[i//8],TEACHERS[i%8]): r+1 for r,i in enumerate(order)}
            print(f' {which} capfe={capfe}: AUC resid {auc:.3f} (raw gain {aucraw:.3f}); true-cell z/rank:', [(CAPS[i][:2],TEACHERS[j],round(float(Z[i,j]),1),rank[(CAPS[i],TEACHERS[j])]) for i in range(4) for j in range(8) if K[i,j]], 'max false z', round(float(np.max(Z[K==0])),1), 'at', [(CAPS[i],TEACHERS[j]) for i,j in [np.unravel_index(np.argmax(np.where(K==0,Z,-9)),Z.shape)]])
    Z,g=resid(T,O,'lp2',True); print(' Z (rows R,M,IF,A; cols',TEACHERS,')'); print(Z)
