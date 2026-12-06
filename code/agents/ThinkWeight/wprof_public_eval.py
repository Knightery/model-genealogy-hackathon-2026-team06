#!/usr/bin/env python3
"""Public evaluation only; require both frozen wprof JSONs before opening either fixed key.
From study root: .venv/bin/python agents/ThinkWeight/wprof_public_eval.py
"""
import json
from pathlib import Path

import numpy as np
from wdir_score import ATOL, TEACHERS, conservative_rank, digest, dump
from wdir_public_eval import PUBLIC, ROOT, counts, truth_sets
from wprof_score import PRIMARY, SECONDARY


def keyed_summary(view, truth):
    cells,sources,caps={}, {}, {}
    def record(val,t,g):
        return {'share':val,'rank13':g['rank13'][t],'rank8':g['rank8'][t],
                'outside_max':g['outside_max'],'margin_over_five_outside':val-g['outside_max'],
                'above_five_outside':val>g['outside_max']+ATOL}
    for t,c in sorted(truth):
        k=t+'|'+c
        cells[k] = record(view['cell']['shares'][k],t,view['cell']['within_cap'][c])
        sources[t] = record(view['source']['shares'][t],t,view['source']['ranks'])
        sc = view['cell']['cap_share']
        caps[c] = {'share_summed_over_13_sources':sc[c],'rank_of_4':conservative_rank(list(sc.values()),sc[c])}
    return {'keyed_cells':cells, 'within_cap_hits':counts(cells.values()),
            'keyed_sources':sources, 'source_hits':counts(sources.values()), 'keyed_cap_aggregate':caps,
            'heldout_prediction_skill':{k:{b:v for b,v in view[k].items() if b.startswith('heldout_skill_')} for k in ('source','cell')}}


def evaluate(score,key):
    truth = truth_sets(key['ground_truth']); gt=key['token_ground_truth']
    true_total = float(sum(gt[c][t] for t,c in truth))
    if not np.isfinite(true_total) or true_total<=0: raise ValueError('invalid public total')
    pred = score['primary']['linear_est_Mtok']
    res={'public_total_Mtok':true_total,'primary_linear_est_Mtok':pred,
         'estimate_over_key':pred/true_total if pred is not None else None,
         'within_factor_two':.5<=pred/true_total<=2 if pred is not None else None,
         'profiles':{}}
    for energy in (PRIMARY,SECONDARY):
        res['profiles'][energy]={}
        for axis in ('layer','expert','column_band'):
            fits=score['profiles'][energy][axis]
            if not fits['available']:
                res['profiles'][energy][axis]={'available':False,'detail':fits}; continue
            res['profiles'][energy][axis]={'available':True,'pooled':keyed_summary(fits['pooled'],truth),
                'training_prompt_folds':{f:keyed_summary(v,truth) for f,v in fits['folds'].items()}}
    return res


def main():
    directory=ROOT/'results/ThinkWeight'; frozen={}; sha={}
    for sid in PUBLIC:
        path=directory/f'wprof_{sid}.json'; sha[sid]=digest(path); d=json.loads(path.read_text())
        if d['student']!=sid or d['primary']['energy']!=PRIMARY or d['primary']['step']!=2 or digest(path)!=sha[sid]:
            raise ValueError(f'{sid}: invalid frozen primary analysis')
        frozen[sid]=d
    out={'score_sha256':sha,'endpoints':{},'method':'Presence only grades frozen ranks; true total Mtok only grades predeclared, unclipped linear calibration. No hard dose gate or refitting. Top-k uses worst tied rank. Report endpoints separately; they are not independent.'}
    for sid,filename in PUBLIC.items():
        key=json.loads((ROOT/'data/keys'/filename).read_text())
        e=evaluate(frozen[sid],key); out['endpoints'][sid]=e
        v=e['profiles'][PRIMARY]['layer']; print(sid,'linear Mtok / public Mtok:', e['primary_linear_est_Mtok'], '/',e['public_total_Mtok'])
        if v['available']:
            c=v['pooled']; h=c['within_cap_hits']; print('keyed cell shares:',{k:v['share'] for k,v in c['keyed_cells'].items()})
            print('within-cap top1/top3 of 13:',h['top1_rank13'],h['top3_rank13'],'/',h['n_keyed'],
                  'top3 listed above five outside:',h['top3_rank8_and_above_five_outside'],';',c['heldout_prediction_skill']['cell'])
        else:
            print('primary unavailable:',v['detail'])
    dump(directory/'wprof_public_eval.json',out)


if __name__=='__main__':main()
