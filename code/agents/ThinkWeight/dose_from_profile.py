"""Complete one dose artifact with the student's OWN measured training energy/token rates.
Does not open public keys or results for any other student. Keeps failed iid scenario for audit.
Neither numeric estimate is a valid hard gate on stream count.
"""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results/ThinkWeight'

def run(tag):
    dp=OUT/f'dose_{tag}.json'; p=json.loads((OUT/f'wprof_{tag}.json').read_text()); d=json.loads(dp.read_text())
    if tag!=d['student'] or tag!=p['student'] or p['primary']['energy']!='trace_delta_grid_sq' or p['primary']['step']!=2:
        raise ValueError('matched same-student profile required')
    primary=p['primary']['linear_est_Mtok']; units=p['stages'][p['primary']['energy']]['per_denominator']
    if primary is None: raise ValueError('unobserved rate is not a dose')
    if 'initial_iid_estimate' not in d:
        d['initial_iid_estimate']={k:d[k] for k in ('est_steps','est_Mtok','est_streams','estimate_status','tokens_per_step_prior')}
    d['self_calibration']=dict(matched_mask=p.get('matched_mask'),matched_endpoint_energy=p['endpoint_total_sq'],
        unit='known matched supervised target tokens; alternative denominators recorded',primary_energy=p['primary']['energy'],
        by_denominator={k:{f:v[f] for f in ('mean_energy_per_Mtok_steps12','energy_alpha_median','norm_alpha_median','linear_total_Mtok_steps12','finite_growth_pairs','growth_pairs')} for k,v in units.items()},
        n_runs=2*4*13,per_cell_and_layer_energy=f"profvec_{tag}.npz",per_source_rates=f"wprof_{tag}.json",
        note='Equal-weight mean over two folds, four capabilities, 13 sources. Target & synthetic on identical sampled weights; sums expanded by inclusion probabilities. Rates are energy/Mtok of the short self-experiment, not an identified historical rate.')
    d.update(est_Mtok=primary,est_streams=primary/100.,est_steps=None,estimate_status='Measured self-training energy rate at 2 optimizer updates, linear extrapolation, not historical token count',hard_cap_allowed=False)
    tmp=dp.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=1,allow_nan=False)+'\n');tmp.replace(dp)
    print(tag,'apparent Mtok, no cap',primary,'energy / M target tokens',units['trace_tokens']['mean_energy_per_Mtok_steps12'])

if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('student',choices=('5ea7dc','397bf0','9e85d3','d13727','466465'));run(q.parse_args().student)
