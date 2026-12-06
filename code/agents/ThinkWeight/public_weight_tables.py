"""Render the two already-scored public isolated checkpoints. No fitting or private inputs."""
import argparse
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parents[2]/'results/ThinkWeight'; IDS=('5ea7dc','397bf0')

def read(p):return json.loads((OUT/p).read_text())

def table(headers,rows):
    esc=lambda v:str(v).replace('|','\\|')
    lines=['| '+' | '.join(map(esc,headers))+' |','|'+'|'.join(['---']+['---:']*(len(headers)-1))+'|']
    return '\n'.join(lines+['| '+' | '.join(map(esc,row))+' |' for row in rows])


def directions():
    ev=read('wdir_public_eval.json')['endpoints'];scores={i:read('wdir_'+i+'.json') for i in IDS}; d=read('wdir_'+IDS[0]+'_diagnostics.json');src=d['sources']
    rows=[];den={i:sum(scores[i][s]['nnls_weight'] for s in src) for i in IDS}
    for s in src:
        row=[s];
        for i in IDS:
            a=scores[i][s];r=a['nnls_weight']/den[i] if den[i] else None
            row.extend([f'{a["cos"]:+.6f}',f'{a["nnls_weight"]:.6f}',f'{r:.3%}' if r is not None else 'NA'])
        rows.append(row)
    lines=['# Signed expert directions: two public endpoints','',table(['Teacher or outside source','5ea7dc cosine','NNLS coefficient','Normalized coefficient','397bf0 cosine','NNLS coefficient','Normalized coefficient'],rows),'',
        'Source columns equally weight the four capabilities. Normalized coefficients describe a geometric fit, not training-token shares. The five `o_` sources are outside controls. Cell scores use a separate joint 52-column fit.','']
    for i in IDS:
        diag=read('wdir_'+i+'_diagnostics.json');v=ev[i]['views']['pooled'];lines.extend([f'## {i}', ''])
        rr=[]
        for metric in ('cos','nnls_weight'):
            g=v[metric]
            for k,t in g['keyed_within_cap'].items():
                rr.append([metric,k,f'{t["score"]:+.6f}',t['rank13'],t['rank8'],f'{t["outside_max"]:+.6f}'])
        lines+=[table(['Score','Keyed cell','Value','Rank of 13','Rank of 8','Highest outside'],rr),'']
        for metric in ('cos','nnls_weight'):
            h=v[metric]['keyed_within_cap_hits'];t=v[metric]['keyed_source_hits'];lines.append(f"- {metric}: within-cap top-1 {h['top1_rank13']}/3 of 13, {h['top1_rank8']}/3 of 8; teacher-level top-3 overlap {t['top3_rank13']}/3 of 13.")
        lines.extend([f"- Replicating open calls: {ev[i]['frozen_gate_evaluation']['cell']}",''])
    return '\n'.join(lines)


def profiles():
    ev=read('wprof_public_eval.json')['endpoints'];lines=['# Expert energy-profile fits and known-token calibrations','',
      'Primary: step-2 re-decoded grid displacement on the same 24 × 32 × 2 groups as the endpoint residual, extrapolated across layer and prompt holdouts. Shares are NNLS energy-shape coefficients normalized to sum to one. A negative held-out skill means the corresponding baseline wins.','']
    for i in IDS:
        out=read('wprof_'+i+'.json');d=read('dose_'+i+'.json');p=ev[i];view=p['profiles']['trace_delta_grid_sq']['layer'];front=read('profile_front_'+i+'.json');lines+=['## '+i,'']
        if view['available']:
            f=out['profiles']['trace_delta_grid_sq']['layer']['pooled']; c=view['pooled'];h=c['within_cap_hits']; rows=[]
            for k in out['caps']:rows.append([k,f"{f['cell']['cap_share'][k]:.3%}",f"{front['teacher']['mean_front_by_cap'][k]:.4f}",f"{front['outsider']['mean_front_by_cap'][k]:.4f}"])
            lines.extend([table(['Capability','Energy-profile share','Teacher: fraction in layers 0–11','Outside: same fraction'],rows),'',
              table(['Source','Source fit share','Sum of its four cell shares'],[[s,f"{f['source']['shares'][s]:.3%}",f"{f['cell']['summed_source_share'][s]:.3%}"] for s in out['sources']]),'',
              table(['Keyed teacher|cap','Cell fit share','Rank of 13','Highest outside'],[[k.replace('|','/'),f"{v['share']:.3%}",v['rank13'],f"{v['outside_max']:.3%}"] for k,v in c['keyed_cells'].items()]),'',
              f"- Keyed cells top-1/top-3 including five outsiders: {h['top1_rank13']}/3 and {h['top3_rank13']}/3. Skills: {c['heldout_prediction_skill']['cell']}."])
        else:lines.append(f'No fit passed numerical acceptance: {view["detail"]}.')
        lines.append(f"- Recovered front fraction {front['target_front_fraction']:.5f}; agentic more front-loaded than the mean of math and IF in both prompt halves for {front['teacher']['agentic_more_front_loaded_both_folds']}/8 teachers, {front['outsider']['agentic_more_front_loaded_both_folds']}/5 outsiders.")
        u=out['stages']['trace_delta_grid_sq']['per_denominator'];lines.extend(['',table(['Denominator','Energy/M at step 1','Energy/M at step 2','Median energy exponent','Median norm exponent','Apparent Mtok step 2'],[[k,f"{v['mean_energy_per_Mtok_steps12'][0]:.5g}",f"{v['mean_energy_per_Mtok_steps12'][1]:.5g}",f"{v['energy_alpha_median']:.3f}",f"{v['norm_alpha_median']:.3f}",f"{v['linear_total_Mtok_steps12'][1]:.5g}"] for k,v in u.items()]),'',
          f"Public keyed total: {p['public_total_Mtok']:.3f} Mtok. The short-run ratio is measured; the historical extrapolation is not a calibrated stream count. Complete per-source profiles: `profvec_{i}.npz`; per-cell rates/ablation fits: `wprof_{i}.json`.",''])
    return '\n'.join(lines)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['signed','profile']);m=a.parse_args().mode
    text=directions() if m=='signed' else profiles();name='wdir_public.md' if m=='signed' else 'wprof_public.md';(OUT/name).write_text(text+'\n');print(text)
