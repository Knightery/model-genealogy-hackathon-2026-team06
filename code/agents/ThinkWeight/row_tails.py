"""Validation only. Does a single file yield a useful ordinary-token shortlist?
Tail thresholds are fixed without labels. Future-edge score is a placebo; no score combines students.
"""
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from lexical import ROOT, lexinfo
from row_eval import OUT, PATHS, get_scores, targets


def auc(x,y):
    finite=np.isfinite(x); y=y[finite].astype(bool)
    return dict(positive=int(y.sum()),negative=int((~y).sum()),auc=float(roc_auc_score(y,x[finite])) if y.any() and not y.all() else None)


def main():
    result={}
    for fam in ('O21','L70'):
        info=None
        for ck,steps in PATHS[fam].items():
            scores=get_scores(fam,ck,OUT); n=len(scores['E2'])
            if info is None: info=lexinfo(fam,n)
            reg=info['regular']; y,energy=targets(fam,ck,None)['ever']; last,elast=targets(fam,ck,None)['last']
            z=ROOT/'results/Main/quantum2'/f'{fam}_{steps[-2]}_{ck}.npz'
            with np.load(z) as q:
                sharp=(q['ns']>=6)&(q['Ls']>0)&(q['Ls']<=q['Us'])&(q['nch']>0)
                if not np.array_equal(q['nch']>0,last):raise ValueError('reference labels not aligned')
            stats={}
            for name,sc in scores.items():
                valid=reg&np.isfinite(sc); ix=np.flatnonzero(valid)
                if not len(ix):continue
                ix=ix[np.argsort(-sc[ix],kind='stable')]; t=max(1,len(ix)//10)
                # Report overlap only when the chosen threshold is not a giant tie.
                records={}
                for side,sl in [('top',ix[:t]),('bottom',ix[-t:])]:
                    records[side]=dict(n=t,moved=int(y[sl].sum()),boundary_ties=int((sc[ix]==sc[sl[-1] if side=='top' else sl[0]]).sum()))
                cut=np.quantile(energy[valid&y],.25)
                mask=valid&(~y|(energy<=cut)); records['weakest_quartile_vs_never']=auc(sc[mask],y[mask]);
                for tag,mask in [('sharp_vs_last_unchanged',valid&(sharp|~last)),('sharp_vs_other_last_moved',valid&last)]:
                    records[tag]=auc(sc[mask],sharp[mask]);
                stats[name]=records
            result[ck]=stats
    with np.load(ROOT/'results/Main/small_rows.npz') as z:y=z['O21:in:5ea7dc>397bf0:nch']>0
    z=ROOT/'results/Solo/untied_O21.npz'; placebo={}
    with np.load(z) as data:
        # Earlier public score predicts a future edge. Earlier weights cannot contain that edge's update.
        for ck in ('5ea7dc','397bf0'):
            placebo[ck]=auc(data['E2_'+ck],y)
    result['out_of_time_same_target']=placebo
    (OUT/'row_tails.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    for ck in ('5ea7dc','397bf0','fe289b'): print(ck,result[ck]['E2'])
    print('future placebo',placebo)

if __name__=='__main__':main()
