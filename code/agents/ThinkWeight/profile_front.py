"""One-student, prespecified front-loading test of matched re-decoded expert energy.
Read raw known-token synthetic energy profiles; no key or other endpoint. Higher front
fraction = larger share of the matched model's update squared norm below layer 12.
"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/ThinkWeight'


def run(tag):
    with np.load(OUT/f'profvec_{tag}.npz',allow_pickle=False) as z:
        if str(z['student'].item())!=tag: raise ValueError('mismatched endpoint')
        caps=z['caps'].tolist();sources=z['sources'].tolist();e=z['trace_delta_grid_sq'];n=z['trace_tokens'][...,2]
        if e.shape!=(2,4,13,3,24,32,2):raise ValueError(e.shape)
        y=z['endpoint_sq'];e=e[:,:,:,2].sum(axis=(-1,-2)); y=y.sum(axis=(1,2))
    f=e[:,:,:,:12].sum(-1)/e.sum(-1); y_frac=y[:12].sum()/y.sum();
    delta=f[:,caps.index('agentic')]-.5*(f[:,caps.index('math')]+f[:,caps.index('IF')]);srcmetrics={}
    for j,s in enumerate(sources):
        srcmetrics[s]=dict(fraction_by_cap_fold={c:f[:,i,j].tolist() for i,c in enumerate(caps)},
                paired_agentic_minus_mean_math_IF=delta[:,j].tolist(),
                energy_per_Mtarget_step2_by_cap={c:(e[:,i,j].sum(-1)*1e6/n[:,i,j]).tolist() for i,c in enumerate(caps)})
    out=dict(student=tag,front_layers='0..11; back 12..23',target_front_fraction=float(y_frac),
             target_front_to_back=float(y_frac/(1-y_frac)),sources=srcmetrics,
             primary='step-2 re-decoded squared grid displacement; HT-expanded before summation; within-source, separate prompt folds. Equal source weight in panel means. Controls are five outside API sources, not student outputs.')
    for panel,ids in [('teacher',[i for i,s in enumerate(sources) if not s.startswith('o_')]),('outsider',[i for i,s in enumerate(sources) if s.startswith('o_')])]:
        d=delta[:,ids];out[panel]=dict(sources=len(ids),agentic_more_front_loaded_both_folds=int((d>0).all(0).sum()),
            mean_delta_by_fold=d.mean(1).tolist(),mean_front_by_cap=dict(zip(caps,f[:,:,ids].mean(axis=(0,2)).tolist())),
            min_max_delta_over_sources_of_fold_avg=[float(d.mean(0).min()),float(d.mean(0).max())])
    (OUT/f'profile_front_{tag}.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    print(tag,'recovered front fraction',round(y_frac,5),*[f'{p}: {out[p]["agentic_more_front_loaded_both_folds"]}/{out[p]["sources"]}' for p in ('teacher','outsider')])

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('student',choices=['5ea7dc','397bf0','9e85d3','d13727','466465']);run(a.parse_args().student)
