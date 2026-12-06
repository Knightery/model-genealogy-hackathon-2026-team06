"""Freeze all parameter-free ratio tests before fitting any token scale. Run locally.
Rows are the paired resampling unit within a family. Report central percentile
intervals for V iid resampled rows, not confidence limits on a training law.
No weights are loaded here. Run `python agents/RowCount/ratios.py` from project root.
"""
from pathlib import Path
import json
import numpy as np

P=Path(__file__).resolve().parents[2]; R=P/'results/RowCount'
FAMILIES=('L70','A9','O21'); SEED=551903; B=2000


def refs(family):
    stages=[v for v in json.loads((P/'results/Main/stages_best.json').read_text()) if v['family']==family]
    out=[]; prev=0
    for row in stages:
        nums=[s[2] for s in row['streams']]; value=None if None in nums else sum(nums)
        if value is not None and family=='A9': value,prev=value-prev,value
        out.append((row,value))
    return out


def main():
    rng=np.random.default_rng(SEED); diagnostics=json.loads((R/'diagnostics.json').read_text())
    result={'estimand':'sum of row sigma^2 = s^2 sum of idealized event counts. Denominator: first edge in family. No fitted dose constant.',
            'tier':'All untied edges use scored checkpoints/public bases only and numeric words, not hash or layout features: FULL and STRICT same.',
            'bootstrap':{'B':B,'seed':SEED,'method':'sample V token IDs with replacement and reuse those IDs across all edges of the family; marginal 2.5/97.5 percentiles. No new training runs.'},
            'saturation_rule':'If >50% of total variance units are in rows with >95% of coordinates flipped, unbounded inversion may dominate. This is word-lattice saturation, not batch-occupancy saturation, which is unobservable.', 'families':{}}
    boots={}
    for fam in FAMILIES:
        edges=[v for v in diagnostics['edges'] if v['family']==fam]; truth=refs(fam)
        assert [v[0]['child'] for v in truth]==[v['child'] for v in edges]
        stacks={k:[] for k in ('energy','fine_m2','stored_m2','alternate','restart','continue')}
        for e in edges:
            with np.load(R/(fam+'_'+e['child']+'.npz')) as f:
                for k in ('energy','fine_m2','stored_m2','alternate'): stacks[k].append(f[k].astype(float))
                for phase in ('restart','continue'): stacks[phase].append(f['energy' if e['phase']==phase else 'alternate'].astype(float))
        x=np.ascontiguousarray(stacks['energy']); n,d=x.shape; total=x.sum(1); rep=np.empty((B,n))
        for j in range(B):
            freq=np.bincount(rng.integers(d,size=d),minlength=d); rep[j]=x@freq
        ratios=total/total[0]; rel=rep/rep[:,[0]]; ci=np.quantile(rel,[.025,.975],axis=0).T; boots[fam]=rep
        sensitivities={k:(np.sum(val,axis=1)/np.sum(val[0])).tolist() for k,val in stacks.items() if k!='energy'}
        target=[None if t is None else t/truth[0][1] for _,t in truth]
        result['families'][fam]={'child':[e['child'] for e in edges],'phase':[e['phase'] for e in edges],
                     'predicted_from_stage_reference':target,'ratio':ratios.tolist(),'ci95':ci.tolist(),
                     'reference_inside_ci':[None if t is None else bool(l<=t<=h) for t,(l,h) in zip(target,ci)],
                     'effective_events_s1':total.tolist(),'total_ci95':np.quantile(rep,[.025,.975],axis=0).T.tolist(),
                     'sensitivity_other_estimators':sensitivities,
                     'above_95pct_flip_share':[e['high_flip_energy_share'] for e in edges],
                     'top1pct_energy_share':[e['top_1pct_energy_share'] for e in edges]}
    np.savez_compressed(R/'bootstrap.npz',**boots)
    (R/'ratios.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for fam,f in result['families'].items(): print(fam,f['ratio'],f['ci95'], 'head',f['above_95pct_flip_share'],flush=True)

if __name__=='__main__': main()
