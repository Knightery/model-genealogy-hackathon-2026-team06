"""Weight-only G12 increment estimator benchmark. Run on node with env.sh sourced.
CUDA_VISIBLE_DEVICES=1 python agents/Dither/benchmark.py [--tier strict|full|both]
No network access, model execution, intermediate topology or prior Gram inputs.
"""
import argparse
from collections import defaultdict, deque
from functools import lru_cache
from itertools import chain, combinations
import json
import os
from pathlib import Path
import struct
import time
import zlib

import numpy as np
import torch
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components

ROOT = Path(os.environ.get('WG_ROOT', Path(__file__).resolve().parents[2]))
DEFAULT_OUT = ROOT / 'results/Dither'
MATRICES = [f'model.layers.{l}.self_attn.{p}_proj.weight' for l in (4,16,28,40) for p in ('q','k')] + ['model.layers.22.mlp.down_proj.weight']
# Frozen benchmark labels only; never used to determine geometry or fit features.
PAIRS = {'full': [('7a7632','b46506'), ('910f15','1b0600'), ('a94957','9082a3'), ('ab8c9a','cb47cd')],
         'strict': [('5ba3ff','e1242b'), ('a39835','b38a45'), ('378bfb','d0f25b'), ('81ae97','fa705e')]}
KS = (4,16,64)
W = 80
Q = 3
SEED = 281901
NULL_SAFETY = 1.10
N_CAL = 3
CHUNK = 131072


def rng(*parts):
    seed = zlib.crc32('|'.join(map(str,parts)).encode(), SEED)
    return torch.Generator(device='cuda').manual_seed(seed)


def hdr(path):
    with path.open('rb') as f:
        n, = struct.unpack('<Q',f.read(8))
        return json.loads(f.read(n)), 8+n


@lru_cache(None)
def locations(repo, base):
    # Header paths are only addresses. No file hashes, file order, modification times,
    # equality of filenames, etc. enter any statistic or graph construction.
    dirs = [Path(h) / ('models--henryac--' + repo) / 'snapshots' for h in os.environ['WG_HUB_DIRS'].split(':')]
    snaps = [p for d in dirs if d.exists() for p in d.iterdir() if p.is_dir()]
    if len(snaps) != 1:
        raise RuntimeError(f'Expected one local snapshot for {repo}; got {snaps}')
    snap, = snaps
    idx = ROOT / 'data/idx' / f'{repo}.json'
    names = {n.replace('model.','model.language_model.',1) if base else n:n for n in MATRICES}
    if idx.exists():
        wm = json.loads(idx.read_text())['weight_map']
        files = sorted(set(snap / wm[k] for k in names))
    else:
        # An incomplete nonchallenge snapshot can be supplemented with the original
        # single-tensor safetensors from the local prior cache. Validate tensor names
        # from their headers exactly as for the snapshot, never infer scores by file.
        extra = ROOT / 'agents/Dither/estimator_inputs' / repo
        files = chain(snap.glob('*.safetensors'), extra.glob('*.safetensors'))
    info = {}
    for p in files:
        h,off = hdr(p)
        for k in names.keys() & h.keys():
            v = h[k]
            assert v['dtype'] == 'BF16'
            info[names[k]] = (p,off+v['data_offsets'][0],tuple(v['shape']))
        if len(info)==len(names): break
    if set(info)!=set(MATRICES): raise KeyError((repo, set(MATRICES)-set(info)))
    return info


def weights(repo, name, base=False):
    p,off,shape = locations(repo,base)[name]
    return np.memmap(p,dtype='<u2',mode='c',offset=off,shape=shape)


def gpu(mm):
    return torch.from_numpy(mm).view(torch.bfloat16).to(device='cuda',dtype=torch.float32)


def geometry(ids, base, name):
    # Center by actual base weights *before* taking dots, and subtract Gram entries
    # in float64. A single centered checkpoint Gram gives every signed edge dot.
    ms = [weights(r,name).reshape(-1) for r in ids]
    b = weights(base,name,True)
    bflat = b.reshape(-1)
    exp = (np.asarray(bflat) >> 7) & 255
    # Exponent fields 0 (subnormal/zero) and 1 have the same physical bf16 ULP.
    np.maximum(exp,1,out=exp)
    assert exp.max()<255
    hist = np.bincount(exp,minlength=256); need = (len(bflat)+3)//4
    cutoff = int(np.searchsorted(np.cumsum(hist),need)); low = exp<=cutoff
    nlow = int(low.sum()); frac = nlow/len(low); del exp
    grams = {k:torch.zeros((len(ms),len(ms)),dtype=torch.float64,device='cuda') for k in ('raw','low_ulp','random_mask')}
    rand = rng(name,'mask'); nr = torch.zeros((),dtype=torch.int64,device='cuda')
    b2 = torch.zeros((),dtype=torch.float64,device='cuda')
    for i in range(0,len(bflat),CHUNK):
        sl = slice(i,i+CHUNK); bb = gpu(bflat[sl]).double(); b2 += bb @ bb
        v = gpu(np.stack([m[sl] for m in ms])).double().sub_(bb)
        grams['raw'].addmm_(v,v.T)
        for k,mask in [('low_ulp', torch.from_numpy(low[sl]).cuda()),('random_mask',torch.rand(len(bb),device='cuda',generator=rand)<frac)]:
            if k=='random_mask': nr += mask.sum()
            w = v * mask; grams[k].addmm_(w,v.T)
    denom = float(b2)
    return {k:g.cpu().numpy()/denom for k,g in grams.items()}, dict(shape=b.shape, elements=b.size, base_norm2=denom,
        low_ulp_exponent_field=cutoff, max_selected_physical_ulp=2.0**(cutoff-134), low_ulp_n=nlow, random_mask_n=int(nr))


def topology(ids,gram,tier):
    norm = np.diag(gram); d = np.sqrt(np.maximum(0,norm[:,None]+norm[None,:]-2*gram))
    np.fill_diagonal(d,0)
    tree = minimum_spanning_tree(d).toarray(); x,y = np.unravel_index(tree.argmax(),tree.shape)
    bridge = [ids[x],ids[y],float(d[x,y])]; tree[x,y] = 0; tree += tree.T.copy()
    n,comp = connected_components(tree,directed=False); assert n==2
    label = {child:i for i,pair in enumerate(PAIRS[tier]) for child in pair}
    edges=[]
    for c in range(n):
        members = np.where(comp==c)[0]; h = members[np.argmin(d[np.ix_(members,members)].sum(1))]
        queue=deque([(h,None,0,-1)]); seen={h}
        while queue:
            i,_,depth,branch = queue.popleft()
            for j in np.flatnonzero(tree[i]):
                if j in seen: continue
                seen.add(j); a,b=ids[i],ids[j]; br=label[b[:6]] if depth==0 else branch
                edges.append(dict(parent=a,child=b,hub=ids[h],depth=depth+1,branch=br,distance=float(d[i,j])))
                queue.append((j,i,depth+1,br))
    assert len(edges)==len(ids)-2 and sorted(e['child'][:6] for e in edges if e['depth']==1)==sorted(label)
    return edges, bridge, d


def factors(delta,g,width,power,need_factors):
    # Randomized left range, reorthogonalized power iterations. Rayleigh-Ritz from
    # B=Q^T D. Do not materialize the dense rank-k reconstruction.
    def qr(x): return torch.linalg.qr(x,mode='reduced')[0]
    omega = torch.randn((delta.shape[1],width),device='cuda',generator=g)
    basis = qr(delta @ omega)
    for _ in range(power): basis = qr(delta @ qr(delta.T @ basis))
    b = basis.T @ delta
    bd = b.double(); cov = bd @ bd.T
    if not need_factors: return float(torch.linalg.eigvalsh(cov)[-1].clamp_min(0).sqrt())
    eig,u = torch.linalg.eigh(cov); ix = torch.arange(width-1,width-max(KS)-1,-1,device='cuda')
    s = eig[ix].clamp_min(0).sqrt().float(); rot = u[:,ix].float()
    return (basis @ rot).contiguous(),s,(b.T @ rot / s.clamp_min(1e-30)).contiguous()


def features(edges,name,denom):
    us=[]; ss=[]; vs=[]; rows=[]; cols=[]; floors=[]; audit=[]
    for e in edges:
        ident = (name,e['parent'],e['child']); delta = gpu(weights(e['child'],name)).sub_(gpu(weights(e['parent'],name)))
        rows.append(delta.sum(1)/np.sqrt(delta.shape[1])); cols.append(delta.sum(0)/np.sqrt(delta.shape[0]))
        u,s,v = factors(delta,rng(*ident,'observed'),W,Q,True)
        us.append(u); ss.append(s); vs.append(v)
        null=[]
        for j in range(N_CAL+1):
            shuffled = torch.empty_like(delta).bernoulli_(0.5,generator=rng(*ident,'sign',j)).mul_(2).sub_(1).mul_(delta)
            null.append(factors(shuffled,rng(*ident,'range',j),32,7,False)); del shuffled
        floor = NULL_SAFETY*max(null[:N_CAL]); floors.append(floor)
        audit.append(dict(s=s.tolist(), calibration_sigma1=null[:N_CAL], holdout_sigma1=null[-1],floor=floor,retained=int((s>floor).sum())))
    U,S,V = map(torch.stack,(us,ss,vs)); floor = torch.tensor(floors,device='cuda')
    grams={}
    for k,v in [('row_pool',rows),('column_pool',cols)]:
        a=torch.stack(v).double(); grams[k]=(a @ a.T).cpu().numpy()/denom
    methods= [f'svd{k}' for k in KS]+['svd_floor']+[f'subspace{k}' for k in KS]
    accum={m:[] for m in methods}; sf = S*(S>floor[:,None])
    for i in range(len(edges)):
        a=U[i].T @ U; b=V[i].T @ V # edge j, i-mode, j-mode
        ab=(a*b).double(); sa=S[i,:,None]*S[:,None,:]
        for k in KS:
            accum[f'svd{k}'].append((ab[:,:k,:k]*sa[:,:k,:k]).sum((1,2))/denom)
            accum[f'subspace{k}'].append((a[:,:k,:k].square()+b[:,:k,:k].square()).sum((1,2))/(2*k))
        accum['svd_floor'].append((ab*(sf[i,:,None]*sf[:,None,:])).sum((1,2))/denom)
    for k,v in accum.items(): grams[k]=torch.stack(v).cpu().numpy().astype(np.float64)
    return grams,audit


def stats(v):
    a=np.asarray(v,dtype=float)
    return dict(n=len(v),mean=float(a.mean()),sd=float(a.std(ddof=1)) if len(a)>1 else None,min=float(a.min()),max=float(a.max()))


def aggregate(grams,edges):
    scores={}
    for k in grams[0]:
        g=np.mean([t[k] for t in grams],axis=0); g=(g+g.T)/2
        if not k.startswith('subspace'):
            n=np.sqrt(np.maximum(0,np.diag(g))); den=n[:,None]*n[None,:]; g=np.divide(g,den,out=np.zeros_like(g),where=den>0)
        scores[k]=g
    groups=defaultdict(list); pairs=[]
    for i,j in combinations(range(len(edges)),2):
        a,b=edges[i],edges[j]; cross=a['hub']!=b['hub']; diff=a['branch']!=b['branch']; idx=len(pairs)
        depth=sorted([a['depth'],b['depth']]); shared=bool({a['parent'],a['child']} & {b['parent'],b['child']})
        tags=[]
        if depth==[1,1] and cross: tags += ['first_nonmatch' if diff else 'first_match']
        if diff and not shared and depth[1]>1:
            tags += ['disjoint_unrelated_any_later']
            if depth[0]>1: tags += ['disjoint_unrelated_later_later']
            if cross and depth[0]>1: tags += ['cross_disjoint_unrelated_later_later']
            if depth[0]==1: tags += ['disjoint_unrelated_first_later']
        if shared and diff and depth==[1,1]: tags += ['shared_parent_siblings']
        if not diff and depth==[1,2]: tags += ['shared_first_second' if shared else 'disjoint_matched_first_second']
        for t in tags: groups[t].append(idx)
        pairs.append(dict(edges=[i,j],groups=tags,shared_endpoint=shared,scores={k:float(s[i,j]) for k,s in scores.items()}))
    summary={}
    for k in scores:
        s={t:stats([pairs[i]['scores'][k] for i in ix]) for t,ix in groups.items()}
        pos=s['first_match']; p=groups['first_match']
        for t in ('first_nonmatch','disjoint_unrelated_later_later','cross_disjoint_unrelated_later_later','disjoint_unrelated_first_later','disjoint_unrelated_any_later'):
            neg=s[t]; neg['z_mean_match']=(pos['mean']-neg['mean'])/neg['sd'] if neg['sd'] else None
            neg['n_match_gt_max']=sum(pairs[i]['scores'][k]>neg['max'] for i in p)
        summary[k]=s
    assert len(groups['first_match'])==4 and len(groups['first_nonmatch'])==12
    return pairs,summary


def endpoint_contrasts(edges,pairs):
    lookup={tuple(p['edges']):p for p in pairs}; out=[]
    for b,e in enumerate(edges):
        if e['depth']!=2: continue
        match=[(i,p) for i,p in enumerate(edges) if p['branch']==e['branch'] and p['depth']==1]
        (s,_),= [(i,p) for i,p in match if p['hub']==e['hub'] and p['child']==e['parent']]
        (d,_),= [(i,p) for i,p in match if p['hub']!=e['hub']]
        sp=lookup[tuple(sorted((s,b)))]['scores']; dp=lookup[tuple(sorted((d,b)))]['scores']
        out.append(dict(later=b,shared_first=s,disjoint_first=d,shared_minus_disjoint={k:sp[k]-dp[k] for k in sp}))
    return dict(comparisons=out,summary={k:stats([p['shared_minus_disjoint'][k] for p in out]) for k in out[0]['shared_minus_disjoint']})


SPEC = dict(topology='MST on pairwise Euclidean distance of base-normalized concatenated weights, cut largest bridge (two hubs), orient each component away from minimum sum distance medoid. Exclude public base as graph vertex; it is only normalization/mask anchor. Scored-only tier reruns topology from scratch. Branch labels are frozen evaluation targets, not inferred teacher labels.',
    signed='For each oriented edge D_m=W_child-W_parent. For method features F, sum <F_i,F_j>/||B_m||_F^2 over all matrices and divide by sqrt of the analogous self-sums. No per-matrix cos averaging. Raw F=D; row F=D 1/sqrt(ncol); column F=D.T 1/sqrt(nrow); low_ulp zeros all but smallest base ULP exponent bins through first bin containing bottom quartile (include all ties); random_mask uses common iid Bernoulli with resulting retained fraction. Masks anchored to public base, not either edge.',
    rsvd='Left Gaussian range width 80; 3 reorthogonalized power iterations; diagonalize (Q.T D)(Q.T D).T in fp64; use paired (U,S,V) factors (sign-preserving) for F=U_k diag(S_k) V_k.T. k=4,16,64, or adaptive: retain up to 64 s_i > 1.10 times max top singular estimate across 3 independent entrywise Rademacher flips of D; null width 32 and 7 power iterations. Fourth independent sign null checks threshold. Zero norm scores zero (no evidence). FP32 multiply TF32 disabled, CPU/CUDA seeds derived by crc32 of matrix and full endpoint IDs; no global RNG dependence.',
    subspace='Unoriented overlap = mean across 9 matrices of (||U_i.T U_j||_F^2 + ||V_i.T V_j||_F^2)/(2k); not a cosine of signed updates.',
    controls='Hard: all 12 off-diagonal first pairs across hubs. Easy: both edges later, disjoint physical endpoints and different matched branch class, within and across hubs; cross-only and broader first/later variants also provided separately. Unrelated means different assigned branches, not verified unrelated training data. Complete pair table including every shared or unclassified pair.',
    summary='Unweighted across individual edge pairs, sd=sample SD (ddof=1); z=(mean of four matches - null mean)/null SD, descriptive only, not an independent-sample significance test. Winner by number of matches strictly above hardest first nonmatch, then by z on the 12 first nonmatches, full tier primary, strict reported as sensitivity. Random mask is a control not a candidate. Shared contrast holds the second edge fixed and switches first edge to its matched other-hub counterpart.')


def run(tier,out):
    f=json.loads((ROOT/'data/families.json').read_text())['G12']; base=f['control']
    scored=set(x.split('/')[-1] for x in json.loads((ROOT/'data/challenge.json').read_text())['students'])
    ids=sorted(r for r in f['members'] if r!=base and (tier=='full' or r in scored))
    print(f'{tier}: geometry on {len(ids)} nonbase checkpoints',flush=True)
    gs=[]; meta=[]
    for name in MATRICES:
        g,m=geometry(ids,base,name); gs.append(g); meta.append(m)
    edges,bridge,dist=topology(ids,np.mean([g['raw'] for g in gs],axis=0),tier)
    E=np.zeros((len(edges),len(ids)))
    for i,e in enumerate(edges): E[i,ids.index(e['child'])]=1; E[i,ids.index(e['parent'])]=-1
    grams=[]; archive={'distance':dist}; audits={}
    for j,name in enumerate(MATRICES):
        t=time.monotonic(); gr={k:E @ g @ E.T for k,g in gs[j].items()}
        extra,a=features(edges,name,meta[j]['base_norm2']); gr.update(extra); grams.append(gr)
        for k,v in gr.items(): archive[f'm{j}_{k}']=v
        audits[name]=dict(**meta[j],spectra_by_edge=a)
        print(f'{tier}: matrix {j+1}/9 {name}, {time.monotonic()-t:.1f}s, {torch.cuda.max_memory_reserved()/1e9:.2f} GB reserved',flush=True)
    np.savez_compressed(out/f'estimator_grams_{tier}.npz',**archive)
    pairs,summary=aggregate(grams,edges)
    rank=sorted((k for k in summary if k!='random_mask'),key=lambda k:(summary[k]['first_nonmatch']['n_match_gt_max'],summary[k]['first_nonmatch']['z_mean_match']),reverse=True)
    return dict(tier=tier,base=base,vertices=ids,cut_bridge=bridge,edges=edges,matrices=audits,pairs=pairs,summary=summary,endpoint_contrasts=endpoint_contrasts(edges,pairs),ranking=rank,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(), per_matrix_file=f'estimator_grams_{tier}.npz')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--tier',choices=['strict','full','both'],default='both'); p.add_argument('--out',type=Path,default=DEFAULT_OUT); args=p.parse_args()
    # No TF32 for comparisons or rank fitting. Limit caching allocator to 8.5 GB.
    torch.set_float32_matmul_precision('highest'); limit=8_500_000_000
    torch.cuda.set_per_process_memory_fraction(limit/torch.cuda.get_device_properties(0).total_memory)
    out=args.out; out.mkdir(parents=True,exist_ok=True)
    result=dict(spec=SPEC,seed=SEED,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),matrix_order=MATRICES,evaluation_targets=PAIRS,tiers={})
    for tier in (['strict','full'] if args.tier=='both' else [args.tier]):
        torch.cuda.reset_peak_memory_stats(); r=run(tier,out); result['tiers'][tier]=r
        if args.tier!='both' or tier=='full':
            target=out/('estimators.json' if args.tier=='both' else f'estimators_{tier}.json'); tmp=target.with_suffix('.json.tmp'); tmp.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n'); tmp.replace(target)
        print(f'{tier}: complete. Best: {r["ranking"][0]}',flush=True)


if __name__=='__main__':
    with torch.inference_mode(): main()
