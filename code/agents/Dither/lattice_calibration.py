"""Second-moment falsification, in addition to flip-rate validation. Offline reduction."""
from collections import defaultdict
import gzip
import json
import math
import numpy as np
from lattice_sample import OUT, save_json


def calibration(trees):
    rows={}; example={}
    for tier,tree in trees.items():
        sums=defaultdict(lambda:np.zeros(12)); examples={}
        for eid,edge in tree.items():
            stage=edge['stage']
            with gzip.open(OUT/'lattice_edges'/(eid+'.jsonl.gz'),'rt') as f:
                for line in f:
                    r=json.loads(line); m=r['model']; w=r['population']/r['sampled']
                    if m['status']!='estimated': continue
                    # Physical energy on exactly the test strata used for the flip comparisons.
                    d2={v[0]:v[2] for v in r['strata']}; test=np.zeros(3)
                    for e,n,ratio,_,_,_,_,rne2,sr2,*_ in m['by_exponent']:
                        if ratio>=2 and n>=64: test+=[d2[e],n*rne2,n*sr2]
                    lo,hi=r['RNE_latent_rms_bounds'][0]; x=m['latent_rms']; un=m['fine_RNE_max_endpoint_error_rms']
                    # Sample identification intervals, not statistical CIs; add conservative
                    # fine-reference endpoint allowance separately. Exponent transfer not assumed here.
                    v=np.array([1, x<lo or x>hi, x+un<lo or x-un>hi, *test*w,
                                test[1]<.5*test[0] or test[1]>2*test[0], test[2]<.5*test[0] or test[2]>2*test[0],
                                w*m['coarse_test_n'], *np.asarray(m['coarse_rate_mae'])*w*m['coarse_test_n']])
                    for key in ('all','stage/'+stage,'edge/'+eid): sums[key]+=v
                    if r['tensor']=='model.layers.0.self_attn.q_proj.weight':
                        examples[eid]=dict(tensor=r['tensor'],sample_n=r['n'],population=r['population'],observed_rms=r['observed_rms'],latent_rms=m['latent_rms'],cos_RNE=m['cos_latent_observed_RNE'],cos_SR=m['cos_latent_observed_SR'],coarse_rate_mae=m['coarse_rate_mae'])
        rows[tier]={}
        for k,v in sorted(sums.items()):
            n,b,wide,obs,rne,sr,br,bs,tw,_,_,_=v
            rows[tier][k]=dict(estimated_tensor_edges=int(n),fine_est_outside_parent_exact_RNE_bounds=int(b),fine_interval_disjoint_parent_exact_RNE_bounds=int(wide),heldout_observed_delta2_expanded=obs,ratio_predicted_to_observed_delta2_RNE=rne/obs if obs else None,ratio_predicted_to_observed_delta2_SR=sr/obs if obs else None,outside_factor_two_RNE_tensor_edges=int(br),outside_factor_two_SR_tensor_edges=int(bs),flip_mae=(v[9:12]/tw).tolist())
        example[tier]=examples
    save_json(OUT/'lattice_calibration.json',dict(schema='Evaluate on the same held-out exponent strata and eligible tensors as coarse flip MAE. Energy ratios are sums of predicted stored delta squared / measured stored delta squared, each expanded by tensor N/sampled. Outside factor 2 = a tensor-edge diagnostic, not a p-value. Identification mismatch compares fine proxy to possible full-sample RMS interval with exact parent and nearest-rounded child. Fine interval adds/subtracts fine-sample child half-gap RMS, not a sampling-confidence interval.',by_tier=rows,fixed_tensor_examples=example))


if __name__=='__main__': calibration(json.loads((OUT/'lattice.json').read_text())['trees'])
