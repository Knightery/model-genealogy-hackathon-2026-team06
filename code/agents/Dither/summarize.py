"""Build the small public summary from measurement files; does not open checkpoints."""
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]; P=ROOT/'results/Dither'
def get(s): return json.loads((P/s).read_text())
def tt(v): return [float(x) for x in v]
def stats(match, null):
    match=np.asarray(match); null=np.asarray(null); mean=float(null.mean()); sd=float(null.std(ddof=1))
    return dict(matches=tt(match),mean_match=float(match.mean()),null_n=len(null),null_mean=mean,null_sample_sd=sd,null_max=float(null.max()),z_each=tt((match-mean)/sd),z_mean=float((match.mean()-mean)/sd),matches_above_max=int((match>null.max()).sum()))

def main():
    l=get('lattice.json'); b=get('estimators.json'); r=get('replay.json'); p=get('products.json'); votes=get('reconstruction.json')
    r['runs']['strict']=get('scored_only/replay.json')['runs']['strict']
    p['pairs']['strict']=get('scored_only/products.json')['pairs']['strict']
    with np.load(ROOT/'results/Superpose/g12_gram.npz') as z:
        ids=list(z['ckpts']); nc=z['nchanged']; pop=int(z['n_elem'].sum())
    out={'version':1,'scope':'G12, weight-only. FULL includes eight intermediate saves; STRICT uses scored weights only (target pair names are validation labels). Stages are numbered independently within tiers.',
         'recommended':'wgsim.recommended_similarity: signed row pooling for contrast against 12 cross-hub first-step nonmatches. wgsim.denoise(rank=4) for signed spectral view; neither is a full-vector latent cosine.',
         'evidence_files':{'lattice_per_tensor_per_edge':'lattice_edges/*.jsonl.gz','histograms_by_stage_module_layer':'lattice_groups.jsonl.gz','exponent_calibration':'lattice_calibration.json','coverage':'lattice_coverage.json','all_estimator_pair_scores_and_sign_null_spectra':'estimators.json','replay_per_matrix':'replay_raw.json.gz','calibrated_disjoint_moments':'products.json','hidden_parent_subsets_and_subspaces':'reconstruction.json'},
         'lattice_schema':l['schema'],'lattice_histograms':{},'estimator_comparison':{},'attenuation':{},'shared_checkpoint_replay':{},'reconstruction':{},'frozen_evaluation_pairs':b['evaluation_targets'],'comparison_spec':b['spec']}
    for tier,j in l['tiers'].items():
        rows=out['lattice_histograms'][tier]={'coverage':j['coverage'],'by_stage':{},'by_edge':j['edges']}
        for k,s in j['stages'].items():
            h=s['hist_population_est']; total=sum(h); zero=l['schema']['histogram']['knots'].index(0)*2+1
            rows['by_stage'][k]=dict(s,changed_fraction_est=1-h[zero]/total,physical_rms_est_fine=s['estimated_subset_latent_F']/math.sqrt(s['estimated_population']))
            edges=[e for e in l['trees'][tier].values() if e['stage']==k]
            rows['by_stage'][k]['bit_changed_fraction_census']=float(sum(nc[:,ids.index(e['parent']),ids.index(e['child'])].sum() for e in edges)/(len(edges)*pop))
    for tier,j in b['tiers'].items():
        target=[tuple(v) for v in b['evaluation_targets'][tier]]; table={}
        for m,s in j['summary'].items():
            hard=[]; scores={}
            for pair in j['pairs']:
                val=pair['scores'][m]; keys=tuple(j['edges'][i]['child'][:6] for i in pair['edges'])
                if 'first_nonmatch' in pair['groups']: hard.append(val)
                if 'first_match' in pair['groups']: scores[frozenset(keys)]=val
            table[m]=stats([scores[frozenset(k)] for k in target],hard)
            table[m]['disjoint_unrelated_later_later']=s['disjoint_unrelated_later_later']
        # Calibrated moments from retained disjoint validation samples; no cosine clipping.
        pr=p['pairs'][tier]; by={tuple(x.split('>')[-1] for x in k.split(':')):d for k,d in pr.items()};
        for method in ('observed','threshold_corrected'):
            table['product_replay_'+method]=stats([by[k][method]['cosine'] for k in target],[v[method]['cosine'] for k,v in by.items() if k not in target]);
        out['estimator_comparison'][tier]=table
        out['attenuation'][tier]=[dict(pair=k,raw=by[k]['observed']['cosine'],corrected=by[k]['threshold_corrected']['cosine'],observed_over_corrected=by[k]['observed']['cosine']/by[k]['threshold_corrected']['cosine'],fine_pilot=by[k]['pilot']['cosine']) for k in target]
        out['shared_checkpoint_replay'][tier]={}
        for k,frs in r['runs'][tier].items():
            v=frs['.032']; model='threshold_continue_paired' if tier=='full' else 'threshold_reset_paired'
            def mm(t): return np.array([t['rms'][0]**2,t['ip'],t['rms'][1]**2]);
            corrected=mm(v['observed']['all']) + mm(v['pilot']['all']) - mm(v[model]['all'])
            out['shared_checkpoint_replay'][tier][k]={'all':{name:row['all'] for name,row in v.items()},'coarse_flip':{name:row['coarsest_quartile']['flip'] for name,row in v.items()},'finest_measured_cos':v['observed']['finest']['cos'],'calibrated_moments_a2_ab_b2':tt(corrected),'calibrated_cos':corrected[1]/math.sqrt(corrected[0]*corrected[2])}
    for tier,j in votes['tiers'].items():
        out['reconstruction'][tier]={}
        for h,row in j['hubs'].items():
            ss=row['subspace']; n=len(ss); rs={}
            for rank in ('8','32'):
                sc=[s['ranks'][rank] for s in ss]; z={}
                for m,v in sc[0].items():
                    if isinstance(v,dict): z[m]={k:float(np.mean([s[m][k] for s in sc])) for k in v}
                rs[rank]=z
            out['reconstruction'][tier][h]={'by_k':row['by_k'],'subspace_n':n,'intersection_zero':sum(s['intersection_dimension']==0 for s in ss),'intersection_full_row_rank':sum(s['intersection_dimension']==s['original_shape'][0] for s in ss),'mean_subspace_metrics':rs}
    (P/'summary.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n'); print('summary.json')
if __name__=='__main__': main()
