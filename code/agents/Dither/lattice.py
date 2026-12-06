"""Compute G12 BF16 lattice study from local checkpoints. See output schema in lattice.json."""
import argparse
from collections import Counter, defaultdict
import concurrent.futures as cf
import gzip
import json
import math
import os
from pathlib import Path
import re

import numpy as np

from lattice_model import KNOTS, STRATA, PRED, MC, measure
from lattice_sample import BASE, CACHE, ROOT, OUT, FAMILY, CAP, BLOCK, coordinates, numeric, save_json, extract_all


def get(repo): return json.loads((CACHE / (repo+'.json')).read_text())


def bundle(r): return np.memmap(CACHE / (r+'.bin'), dtype='<u2', mode='r')


def view(buf, v):
    start = v['offset']//2
    return buf[start:start+v['n']]


def strict_tree():
    """Independent of FULL roots, edges, metrics, intermediate existence and module file layout."""
    repos = [BASE]+sorted(r for r in FAMILY['members'] if FAMILY['split'][r]!='non-challenge')
    metas = [get(r)['tensors'] for r in repos]; bs = [bundle(r) for r in repos]
    gram = np.zeros((len(repos),len(repos))); used=0
    for k in sorted(set.intersection(*(set(m) for m in metas))):
        vs = [m[k] for m in metas]
        if not all(v['dtype']=='BF16' and v['shape']==vs[0]['shape'] for v in vs): continue
        a = np.stack([numeric(view(b,v)) for b,v in zip(bs,vs)])
        a -= a[:1].copy(); gram += (a@a.T)*(math.prod(vs[0]['shape'])/a.shape[1]); used+=1
    dist = np.maximum(np.diag(gram)[:,None]+np.diag(gram)[None,:]-2*gram,0)
    vis={0}; edges=[]
    while len(vis)<len(repos):
        _,i,j = min((dist[i,j],i,j) for i in vis for j in range(len(repos)) if j not in vis)
        edges.append((repos[i],repos[j])); vis.add(j)
    return edges,dict(method='Prim MST on sampled parameter-count-weighted squared Frobenius distance; oriented from supplied base. No FULL prior, intermediate, hash or layout features.',nodes=repos,tensors_used=used,squared_distances=dist.tolist())


def stages(pairs):
    parent = {c:p for p,c in pairs}
    if len(parent)!=len(pairs): raise ValueError('non-tree')
    out = {}
    for p,c in pairs:
        chain=[c]
        while chain[-1] != BASE:
            v=parent[chain[-1]]
            if v in chain: raise ValueError('cycle')
            chain.append(v)
        eid=p[:6]+'_'+c[:6]; depth=len(chain)-1
        out[eid]=dict(parent=p,child=c,depth=depth,stage='base_to_hub' if depth==1 else f'chain_{depth-1}',hub=chain[-2])
    return out


def transport_check(repo):
    """Compare all sampled coordinates of two tensors per checkpoint with wg.load_raw, offline only."""
    import wg
    import socket
    from unittest.mock import patch
    hdr = get(repo); meta=hdr['tensors']; buf=bundle(repo)
    rp = next(d for h in os.environ['WG_HUB_DIRS'].split(':') for d in Path(h).glob(f'models--henryac--{repo}/snapshots/{hdr["snapshot"]}'))
    names=['model.layers.0.self_attn.q_proj.weight','model.layers.0.layer_scalar']; rows=[]
    idx = rp/'model.safetensors.index.json'
    wm=json.loads(idx.read_text())['weight_map'] if idx.exists() else {}
    actual = {k:k.replace('model.','model.language_model.',1) if repo==BASE else k for k in names}
    if not idx.exists():
        import struct
        for path in sorted(rp.glob('*.safetensors')):
            with path.open('rb') as f:
                n,=struct.unpack('<Q',f.read(8)); h=json.loads(f.read(n))
            for k in actual.values():
                if k in h: wm[k]=path.name
            if all(k in wm for k in actual.values()): break
    def offline(*args,**kwargs): raise RuntimeError('network forbidden')
    def local(_,fn):
        f=rp/fn
        if not f.is_file(): raise FileNotFoundError(f)
        return str(f)
    with patch.object(wg,'name2file',lambda _:wm),patch.object(wg,'fetch',local),patch.object(socket.socket,'connect',offline):
        for name,k in actual.items():
            dt,mm=wg.load_raw(repo,k); ref = mm.reshape(-1)[coordinates(name,mm.size)]
            rec=view(buf,meta[name]); same=dt=='BF16' and ref.tobytes()==rec.tobytes()
            rows.append(dict(name=name,dtype=dt,n=len(ref),identical=same))
            if not same: raise RuntimeError(f'wg.load_raw mismatch: {repo}:{name}')
    return rows


def measure_edge(item):
    eid,(p,c) = item; pa,ca = get(p)['tensors'],get(c)['tensors']; pb,cb = bundle(p),bundle(c)
    fn = OUT / 'lattice_edges' / (eid+'.jsonl.gz'); tmp=fn.with_suffix('.tmp')
    cov=dict(parent_only=sorted(set(pa)-set(ca)),child_only=sorted(set(ca)-set(pa)),non_BF16=[],errors=[],tensors=0,sample_elements=0,population=0,nonfinite=0,census_tensors=0)
    with gzip.open(tmp,'wt',compresslevel=5) as f:
        for name in sorted(set(pa)&set(ca)):
            a,b = pa[name],ca[name]
            if (a['dtype'],b['dtype'])!=('BF16','BF16'):
                cov['non_BF16'].append([name,a['dtype'],b['dtype']]); continue
            try:
                if a['shape']!=b['shape']: raise ValueError(f'shape mismatch {a["shape"]} vs {b["shape"]}')
                pop=math.prod(a['shape']); r=measure(view(pb,a),view(cb,b),pop,eid+':'+name)
                layer=re.fullmatch(r'model\.layers\.(\d+)\.(.+)',name)
                r.update(edge=eid,tensor=name,shape=a['shape'],layer=int(layer[1]) if layer else 'global',module=layer[2] if layer else name.removeprefix('model.'))
                f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n'); cov['tensors']+=1
                cov['sample_elements']+=r['sampled']; cov['nonfinite']+=r['nonfinite']; cov['population']+=pop; cov['census_tensors']+=int(r['sampled']==pop)
            except Exception as exc: cov['errors'].append([name,repr(exc)])
    tmp.replace(fn); print(eid,cov['tensors'],'tensors',len(cov['errors']),'errors',flush=True)
    return eid,cov


class Group:
    def __init__(self):
        self.h=np.zeros(2*len(KNOTS)+1,dtype=np.int64); self.hw=np.zeros(len(self.h)); self.pop=self.obs2=self.p2=self.lat2=self.respop=self.resobs2=0.; self.bound2=np.zeros((2,2)); self.moment=np.zeros(4); self.testn=0.; self.mae=np.zeros(3); self.status=Counter(); self.wins=Counter(); self.n=0; self.range=[math.inf,-math.inf]
    def add(self,r):
        h=np.asarray(r['hist']); pop=r['population']; self.h+=h; self.hw+=h*(pop/r['sampled']); self.pop+=pop; self.n+=r['n']; self.range=[min(self.range[0],r['parent_ulp_extrema'][0]),max(self.range[1],r['parent_ulp_extrema'][1])]; self.obs2+=pop*r['observed_rms']**2; self.p2+=sum(v[5] for v in r['strata'])*pop/r['sampled']; self.bound2+=pop*np.asarray(r['RNE_latent_rms_bounds'])**2
        m=r['model']; self.status[m['status']]+=1
        if m['status']=='estimated':
            self.respop+=pop; self.resobs2+=pop*r['observed_rms']**2; self.lat2+=pop*m['latent_rms']**2
            self.moment+=pop*np.array([m['quadrature_x2'],*m['model_moments']]); w=m['coarse_test_n']*pop/r['sampled']; self.mae+=w*np.asarray(m['coarse_rate_mae']); self.testn+=w
            a,b,_=m['coarse_rate_mae']; self.wins['RNE' if a<b else 'SR' if b<a else 'tie']+=1
    def export(self):
        xx,yy,syy,xy=self.moment
        return dict(tensor_edges=sum(self.status.values()),sample_n=self.n,population=int(self.pop),hist=self.h.tolist(),hist_population_est=self.hw.tolist(),parent_ulp_extrema=self.range,observed_F_est=math.sqrt(self.obs2),observed_rms=math.sqrt(self.obs2/self.pop),parent_F_est=math.sqrt(self.p2),RNE_latent_F_bounds_est=np.sqrt(self.bound2).tolist(),model_status=dict(self.status),estimated_population=int(self.respop),estimated_subset_observed_F=math.sqrt(self.resobs2),estimated_subset_latent_F=math.sqrt(self.lat2) if self.respop else None,estimated_subset_cos_RNE=float(xy/math.sqrt(xx*yy)) if xx*yy else None,estimated_subset_cos_SR=float(math.sqrt(xx/syy)) if syy else None,coarse_test_population_est=self.testn,coarse_flip_rate_mae=(self.mae/self.testn).tolist() if self.testn else None,tensor_wins=dict(self.wins))


def definitions():
    return dict(delta='decoded child minus decoded parent in float64 weight units. z=delta/parent_ULP, NOT a BF16 code subtraction. ULP=2**(max(exponent_field,1)-134); exact zero = field -1; nonzero subnormals = field 0. Numeric sign-zero changes do not count as flips.',
                histogram=dict(knots=KNOTS.tolist(),definition='2K+1 signed bins: (-inf,k0), {k0}, (k0,k1), {k1}, ..., {klast}, (klast,+inf). Open intervals include all off-knot values. Fractional count is separately z!=trunc(z), not all inter-knot bins. Values outside +/-256 retained in tails plus observed extrema.'),strata_columns=STRATA,by_exponent_prediction_columns=PRED,
                sampling=dict(cap=CAP,block=BLOCK,algorithm='All elements in row-major order if N<=cap. Else PCG64 seeded by little-endian first 8 SHA256 bytes of UTF-8 lattice-v1:<canonical tensor name>. Uniform random cyclic shift in [0,N), then 1024 of floor(N/64) aligned 64-element blocks without replacement, add shift mod N, flatten and sort. Same coords at both endpoints and across tiers. Equal marginal inclusion, not IID. n is finite pair count; sampled includes excluded nonfinite; population=N. Hist and stratum sums are raw sample counts. Group hist_population_est expands each tensor by N/sampled. Stage totals pool edge exposures, not unique parameters.'),
                bounds='Sample RMS intervals and population-expanded F intervals under nearest BF16 rounding: rows [parent exact, child rounded] and [both endpoints rounded]; columns lower,upper. Use directional half-gaps, not symmetric approximation at powers of two. Intervals are identification bounds for sampled coordinates, not finite-population confidence intervals.',
                models='Within each edge and tensor, assume signed physical increments exchangeable across parent exponent and independent of parent conditional on tensor. Fine reference: all normal parents at or below smallest exponent covering max(128,ceil(2% of finite sample)); empirical signed decoded deltas approximate latent updates. RMS is gated on exceeding conservative one-rounded-endpoint uncertainty on fine subset; at least one test exponent with n>=64. Estimates absent otherwise, bounds retained. Fit does not observe training history. Nonzero coarse exponents above cutoff never used for fitting. Run independent of teacher labels.',
                forward='For each exponent, 2048 deterministic stratified quantiles sampled from fine empirical law and paired with independent draws with replacement of observed parents in that exponent. Target=parent+draw. RNE: nearest real BF16 with ties to even. SR: choose bracketing BF16 values with unbiased stochastic probabilities. Integrate Bernoulli expectation exactly conditional on draws. Locally uniform SR gives min(abs(x)/ULP,1) flips. Not a model of independent two-endpoint residuals. Null = fine flip rate held constant at every exponent. MAE arrays ordered [RNE,SR,constant], evaluated only on coarser bins with n>=64, weighted by n then N/sampled across tensors. No iid p-values; quantile quadrature, clustered sampling and transfer add uncertainty.',
                size='Conditional latent_rms = RMS physical fine delta; latent_F_est=sqrt(N)*latent_rms. Observed uses actual stored deltas. Group subset sums squared norms ONLY where estimable. All other tensor-edges have measured norms and model-dependent intervals, not zero latent updates.',
                cosine='Single-edge transfer factor = predicted E[xy]/sqrt(E[x²]E[y²]), x empirical fine latent proxy, y simulated stored update. E[xy]=E[x²] for SR. This is not a directly measured true cosine. Pair attenuation approximately product only with uncorrelated residuals across two edges and appropriate alignment independence; not valid by default for shared checkpoints.',
                tiers='FULL uses supplied 27-step prior plus both base->hub edges. STRICT independently estimates an observable tree from scored & base weights only. Stage is depth relative to tier root, not the count of unobserved training stages. Shared ordered edges use identical files. File layout, index, and snapshot path are transport only.')


def run(tiers, workers):
    OUT.mkdir(exist_ok=True,parents=True); (OUT/'lattice_edges').mkdir(exist_ok=True)
    trees={}; provenance={}
    if 'STRICT' in tiers:
        edges,provenance['STRICT']=strict_tree(); trees['STRICT']=stages(edges)
    if 'FULL' in tiers:
        prior=json.loads((ROOT/'results/shared/g12_tree_prior.json').read_text()); edges=[(BASE,h) for h in prior['hubs'].values()]+[(e['parent'],e['child']) for e in prior['edges']]; trees['FULL']=stages(edges); provenance['FULL']=prior['source']
    unique={k:(e['parent'],e['child']) for tree in trees.values() for k,e in tree.items()}; repos=sorted({r for es in unique.values() for r in es}); eid_rows=sorted(unique.items())
    audit={r:transport_check(r) for r in repos}; save_json(OUT/'lattice_transport.json',audit)
    with cf.ProcessPoolExecutor(workers) as pool: cov=dict(pool.map(measure_edge,eid_rows))
    save_json(OUT/'lattice_coverage.json',cov)
    from lattice_groups import summarize
    summarize(trees,provenance,cov,definitions())
    if any(v['errors'] or v['nonfinite'] for v in cov.values()): raise RuntimeError('partial results; see lattice_coverage.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--tier',choices=['both','FULL','STRICT'],default='both'); parser.add_argument('--workers',type=int,default=8); parser.add_argument('--extract',action='store_true'); a=parser.parse_args()
    if a.extract: extract_all('strict' if a.tier=='STRICT' else 'all',a.workers)
    run(['FULL','STRICT'] if a.tier=='both' else [a.tier],a.workers)
