"""Reduce sampled tensor-edge records into size-weighted tier/stage/layer/module tables."""
from collections import defaultdict
import gzip
import json
import platform

import numpy as np

from lattice_sample import OUT, save_json


def summarize(trees, provenance, cov, schema):
    from lattice import Group
    grouped='lattice_groups.jsonl.gz'
    out=dict(schema_version=1,versions=dict(python=platform.python_version(),numpy=np.__version__),schema=schema,
             files=dict(tensor_edges='lattice_edges/<edge_id>.jsonl.gz',groups=grouped,coverage='lattice_coverage.json',transport_check='lattice_transport.json'),
             edge_provenance=provenance,trees=trees,tiers={})
    schema['groups']='Each grouped JSONL row has tier and group key; joint=[stage, layer, module]. Stage curves contain population-expanded rates on held-out exponents (ratio>=2, n>=64); observed is observed flips. Curves pool eligible strata by ULP relative to tensor fine cutoff.'
    schema['cosine_bounds']='RNE_latent_observed_cosine_bounds rows correspond to the two size-bound models. Bounds are conservative ratios of bounded inner product and bounded norms. null when observed delta is zero (cosine undefined).'
    with gzip.open(OUT/(grouped+'.tmp'),'wt',compresslevel=6) as gf:
        for tier,tree in trees.items():
            by=defaultdict(Group); curves=defaultdict(lambda: np.zeros(6)); num={}
            for eid,meta in sorted(tree.items()):
                stage=meta['stage']; num[eid]=0
                with gzip.open(OUT/'lattice_edges'/(eid+'.jsonl.gz'),'rt') as f:
                    for line in f:
                        r=json.loads(line); num[eid]+=1
                        layer=str(r['layer']); mod=r['module']
                        for key in [('total',),('edge',eid),('stage',stage),('layer',layer),('module',mod),('joint',stage,layer,mod)]: by[key].add(r)
                        for e,n,ratio,obs,rne,sr,null,*_ in r['model'].get('by_exponent',[]):
                            if ratio < 2 or n < 64: continue
                            w=n*r['population']/r['sampled']; curves[stage,ratio]+=np.array([n,w,w*obs,w*rne,w*sr,w*null])
            summary=dict(edges={},stages={},coarse_curves={},coverage=dict(expected_edges=len(tree),tensor_edges=sum(num.values()),sampled_coordinates=sum(cov[k]['sample_elements'] for k in tree),nonfinite=sum(cov[k]['nonfinite'] for k in tree),errors=sum(len(cov[k]['errors']) for k in tree),census_tensor_edges=sum(cov[k]['census_tensors'] for k in tree)))
            for key,group in sorted(by.items()):
                row=group.export()
                if key[0]=='total': summary['total']=row
                elif key[0]=='stage': summary['stages'][key[1]]=row
                elif key[0]=='edge': summary['edges'][key[1]]=row
                else: gf.write(json.dumps(dict(tier=tier,group=key,**row),separators=(',',':'),allow_nan=False)+'\n')
            for (stage,ratio),(n,w,a,b,c,d) in sorted(curves.items()):
                summary['coarse_curves'].setdefault(stage,[]).append(dict(ratio=ratio,sampled_n=int(n),population_est=w,observed=a/w,RNE=b/w,SR=c/w,constant=d/w))
            out['tiers'][tier]=summary
    (OUT/(grouped+'.tmp')).replace(OUT/grouped); save_json(OUT/'lattice.json',out)
    print('wrote',OUT/'lattice.json',flush=True)
