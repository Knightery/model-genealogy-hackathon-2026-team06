"""Evaluate frozen student-only scores; this file, not the extractor, may open reference arrays.

python agents/ThinkWeight/row_eval.py [--raw-dir results/ThinkWeight] [--families O21 L70 G12 G31]
No public labeled non-control in A9. All IDs below are either public evaluation endpoints or
intermediate endpoints needed ONLY to construct movement labels for those public files.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from lexical import ROOT, lexinfo

PATHS = {'O21': {'5ea7dc': ['base','9e85d3','d13727','5ea7dc'], '397bf0': ['base','9e85d3','d13727','5ea7dc','397bf0']},
         'L70': {'fe289b':['base','9a2b75','fb32c4','fe289b']},
         'G12': {'378bfb':['1332fa','c6777c','378bfb'], 'd0f25b':['1332fa','7bb2db','d0f25b']},
         'G31': {'fc7a68':['f1321c','fc7a68'], 'd3b383':['f1321c','d3b383']}}
OUT = ROOT/'results/ThinkWeight'


def get_scores(fam, ck, rawdir):
    """Load only features computed independently on `ck`. Deliberately no T_, E3l_, E4 step."""
    tied = fam.startswith('G')
    with np.load(ROOT/'results/Solo'/f'{"tied" if tied else "untied"}_{fam}.npz') as a:
        scores = {k:a[f'{k}_{ck}'] for k in (('E3s',) if tied else ('E1','E2'))}
    if rawdir:
        path = Path(rawdir)/f'rows_{fam}_{ck}.npz'
        if path.is_file():
            with np.load(path) as a:
                scores.update({k:a[k] for k in a.files if k.startswith(('fold_','bit_','norm_','nbr_','ratio_','decay_')) and not k.endswith('_bin')})
    return scores


def targets(fam, ck, stage_data):
    path = PATHS[fam][ck]
    intensity2, movements = [], []
    for a,b in zip(path,path[1:]):
        if fam.startswith('G'):
            names,nch,l2 = stage_data
            i = names.index(f'{fam}:{a}>{b}')
            n,x = nch[i], l2[i]
        else:
            name = 'base_rows' if a == 'base' else 'small_rows'
            with np.load(ROOT/'results/Main'/f'{name}.npz') as f:
                k = f'{fam}:in:{a}>{b}:'
                n,x = f[k+'nch'], f[k+'l2']
        movements.append(n>0); intensity2.append(x.astype(float)**2)
    result = {'ever':(np.logical_or.reduce(movements),np.sum(intensity2,axis=0)),
              'last':(movements[-1],intensity2[-1])}
    if fam.startswith('G'):
        with np.load(ROOT/'results/Solo'/f'tied_{fam}.npz') as f:
            # This is a ground-truth target only. Direct base->endpoint binary, no energy available here.
            result['base_direct'] = (f[f'E3l_{ck}'], None)
    return result


def conditional_auc(s,y,group):
    """Mann-Whitney on within-stratum pairs only, ties 1/2; no fitting or label pooling."""
    order = np.lexsort((s,group)); s,y,g = s[order],y[order],group[order]
    if not len(s): return None
    groupstart = np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    starts = np.r_[0,np.flatnonzero((g[1:]!=g[:-1])|(s[1:]!=s[:-1]))+1]
    ends = np.r_[starts[1:],len(s)]
    # 1-based ranks, averaged at ties; subtract preceding groups' counts below.
    ranks = np.repeat((starts+1+ends)/2,ends-starts)
    pos = np.add.reduceat(y.astype(np.int64),groupstart)
    total = np.diff(np.r_[groupstart,len(s)]); pairs = pos*(total-pos)
    U = np.add.reduceat(y*ranks,groupstart)-pos*groupstart-pos*(pos+1)/2
    if not pairs.sum(): return None
    return dict(auc=float(U.sum()/pairs.sum()),pairs=int(pairs.sum()),groups=int((pairs>0).sum()),
                negatives_in_matched_strata=int((total-pos)[pairs>0].sum()), positives_in_matched_strata=int(pos[pairs>0].sum()))


def evaluate(s,y,energy,lex,ordinary):
    mask = np.isfinite(s) & (lex['regular'] if ordinary else True)
    x,lab = s[mask],y[mask].astype(bool)
    n,p = int(mask.sum()),int(lab.sum())
    ret = dict(n=n,pos=p,neg=n-p,prevalence=p/n if n else None,auc=None,ap=None,matched=None)
    if n and p and p!=n:
        ret['auc'] = float(roc_auc_score(lab,x)); ret['ap'] = float(average_precision_score(lab,x))
        ret['matched'] = conditional_auc(x,lab,lex['strata_freq'][mask])
    if energy is not None and p>2 and np.ptp(x[lab]) and np.ptp(energy[mask][lab]):
        ret['rho_positive_energy'] = float(spearmanr(x[lab],energy[mask][lab]).statistic)
    return ret


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--families',nargs='+',default=list(PATHS),choices=PATHS)
    ap.add_argument('--raw-dir',default=str(OUT)); ap.add_argument('--out',default=str(OUT/'row_public.json')); args=ap.parse_args()
    stage_data = None
    if any(f.startswith('G') for f in args.families):
        with np.load(ROOT/'results/Main/stage_rows.npz') as a:
            stage_data=(list(a['stages']),a['nch'],a['l2'])
    out={}; lex_cache={}
    for fam in args.families:
        for ck in PATHS[fam]:
            sc=get_scores(fam,ck,args.raw_dir); n=len(next(iter(sc.values())))
            if n not in lex_cache: lex_cache[n]=lexinfo(fam,n,pooled=True)
            lex=lex_cache[n]; sc.update(id_prior=-np.arange(n),regular_prior=lex['regular'].astype(float),pooled=lex['counts'])
            truth=targets(fam,ck,stage_data); entry={}
            for mode,(y,e) in truth.items():
                if mode=='last' and len(PATHS[fam][ck])==2: continue # identical to 'ever'
                entry[mode]={key:{label:evaluate(score,y,e,lex,ordinary) for ordinary,label in [(False,'all'),(True,'ordinary')]} for key,score in sc.items()}
            # Token rank under the score, not the delta. Tied positions get midrank.
            entry['ergo_ids']=lex['ergo_ids']; entry['ergo_score_ranks']={key:[float(rankdata(-score,nan_policy='omit')[i]) if np.isfinite(score[i]) else None for i in lex['ergo_ids']] for key,score in sc.items()}
            out[f'{fam}:{ck}']=entry
            print(fam,ck,'ever',entry['ever']['pooled']['all']['pos'],'/',n,flush=True)
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    Path(args.out).write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')

if __name__ == '__main__':main()
