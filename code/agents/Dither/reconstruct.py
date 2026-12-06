"""Hide the two G12 hubs, reconstruct their stored bf16 values, and test shared column spaces.

On node: source /home/team06/wg/env.sh; python agents/Dither/reconstruct.py
Only reads locally cached tensors. Use --tier strict for a run without even opening the tree prior.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, permutations
import json
import os
from pathlib import Path
import struct
import time

# Keep this CPU job small even when wg/env.sh requests 24 or more BLAS threads.
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '2'
import numpy as np
import scipy
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform

ROOT = Path(__file__).resolve().parents[2]
HIDDEN = ('7bb2dbb1e1cf4ee3b650eb6e0ea314db', 'c6777ca8f4c040c7bf97eff9eca00686')
SEED = 20417
MODULES = [f'self_attn.{p}_proj' for p in 'qkvo'] + [f'mlp.{p}_proj' for p in ('gate', 'up', 'down')]

def name(layer, module):
    return f'model.layers.{layer}.{module}.weight'

SELECT = [name(l, m) for l, m in [(9, 'self_attn.q_proj'), (20, 'mlp.down_proj'), (34, 'self_attn.k_proj')]]
WIDE = [name(l, 'self_attn.k_proj') for l in (5, 23, 41)]
PANEL = [name(l, m) for l in (4, 22, 40) for m in MODULES] + WIDE
SUBSPACE = WIDE + [name(22, 'self_attn.q_proj')]

def read_json(p):
    return json.loads(p.read_text())

@lru_cache(None)
def snapshot(repo):
    roots = os.environ['WG_HUB_DIRS'].split(':')
    for root in roots:
        snaps = sorted((Path(root) / ('models--henryac--' + repo) / 'snapshots').glob('*'))
        if len(snaps) == 1:
            return snaps[0]
        if len(snaps) > 1:
            raise ValueError(f'ambiguous local snapshot for {repo}')
    raise FileNotFoundError(f'no cached snapshot for {repo}')

@lru_cache(None)
def index(repo):
    return read_json(ROOT / 'data' / 'idx' / (repo + '.json'))['weight_map']

def tensor(repo, tensor_name, index_ref):
    # Nonchallenge checkpoints may lack indices. Consult a scored tensor index only for
    # addressing, verifying the exact name in the actual header. No hash or layout features.
    path = snapshot(repo) / index(index_ref)[tensor_name]
    with path.open('rb') as f:
        size, = struct.unpack('<Q', f.read(8))
        info = json.loads(f.read(size))[tensor_name]
    assert info['dtype'] == 'BF16'
    return np.memmap(path, mode='r', dtype='<u2', offset=8+size+info['data_offsets'][0], shape=tuple(info['shape']))

def f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)

def stratified(length, stride, rng):
    assert length % stride == 0
    return np.arange(0, length, stride) + rng.integers(stride, size=length//stride)

def get_sample(repos, tensor_name, seed, ref):
    rng = np.random.default_rng(seed)
    arr = []
    for r in repos:
        x = tensor(r, tensor_name, ref.get(r, r))
        if not arr:
            shape = x.shape
            ix = np.ix_(stratified(shape[0], 16, rng), stratified(shape[1], 16, rng))
        assert x.shape == shape
        arr.append(x[ix].ravel())
    return np.stack(arr), shape

def cluster(ix, distance, k):
    if len(ix) == k:
        return [[i] for i in ix]
    tree = linkage(squareform(distance[np.ix_(ix, ix)], checks=False), method='average')
    groups = cut_tree(tree, n_clusters=k).ravel()
    return [[i for i, a in zip(ix, groups) if a == g] for g in sorted(set(groups))]

def select_strict(candidates):
    """Called before loading any masked hub or tree. No repo IDs used as features."""
    dist2 = np.zeros(len(candidates)*(len(candidates)-1)//2)
    for i, t in enumerate(SELECT):
        u, _ = get_sample(candidates, t, SEED+i, {})
        x = f32(u).astype('d')
        dist2 += pdist(x, 'sqeuclidean') / (x*x).sum(axis=1).mean()
    d = squareform(np.sqrt(dist2))
    groups = cluster(list(range(len(d))), d, 2)
    record = []
    for g in groups:
        chains = cluster(g, d, 4)
        reps, costs = [], []
        for c in chains:
            rest = [i for i in g if i not in c]
            cost = (d[np.ix_(c, rest)]**2).mean(axis=1)
            reps.append(candidates[c[int(cost.argmin())]])
            costs.append({candidates[i]: float(v) for i, v in zip(c, cost)})
        record.append(dict(chains=[[candidates[i] for i in c] for c in chains],
                           reps=sorted(reps), outside_chain_mean_sqdist=costs))
    return record, dict(candidate_order=candidates, pairwise_distance=d.tolist(), groups=record)

def match_for_scoring(groups):
    # Anonymized (already frozen) four-member estimates must be assigned to the two
    # parent IDs for scoring. Use total median group-to-parent distance on one selection
    # tensor. Cannot change a single chain, representative, subset, or prediction.
    reps = [r for g in groups for r in g['reps']]
    u, _ = get_sample(reps + list(HIDDEN), SELECT[0], SEED, {})
    x = f32(u).astype('d')
    cost = np.array([[np.median(((x[4*i:4*i+4] - x[8+j])**2).sum(axis=1)) for j in range(2)] for i in range(2)])
    perm = min(permutations(range(2)), key=lambda p: sum(cost[i,j] for i,j in enumerate(p)))
    return {HIDDEN[j]: groups[i]['reps'] for i,j in enumerate(perm)}, cost.tolist(), [HIDDEN[j] for j in perm]

# Accumulate additive quantities only. Distinct winning patterns have equal multiplicity,
# so weighting all winning children uniformly is also uniform over winning patterns.
FIELDS = ('N', 'tie_N', 'uniform_exact', 'uniform_sse', 'coord_random_exact', 'coord_random_sse',
          'min_abs_exact', 'min_abs_sse', 'uniform_child_exact', 'uniform_child_sse',
          'uniform_exact_on_ties', 'coord_random_exact_on_ties', 'min_abs_exact_on_ties')

def vote(raw, b, rnd):
    u = np.sort(raw, axis=0)  # Canonical order for the two realizable tie rules; uint16, not floats.
    n, m = u.shape
    counts = np.ones(u.shape, dtype=np.uint8)
    for i,j in combinations(range(n),2):
        eq = u[i] == u[j]
        counts[i] += eq
        counts[j] += eq
    high = counts.max(axis=0)
    win = counts == high
    nw = win.sum(axis=0)
    tie = nw > high
    eqb = u == b
    se = (f32(u).astype('d')-f32(b))**2
    exact = (win & eqb).sum(axis=0)/nw
    sse = (win*se).sum(axis=0)/nw
    # Fixed coordinate RNG, independent of all child IDs/values and of parent. Select
    # among SORTED winning entries (same multiplicity); invariant to input order.
    j = ((win.cumsum(axis=0)) > np.floor(rnd*nw)).argmax(axis=0)
    k = np.where(win, u & 0x7fff, 0xffff).argmin(axis=0)  # smallest magnitude; raw order for +/- ties
    col = np.arange(m)
    v, w = eqb[j,col], eqb[k,col]
    return np.array([m,tie.sum(),exact.sum(),sse.sum(),v.sum(),se[j,col].sum(),w.sum(),se[k,col].sum(),
                     eqb.sum()/n,se.sum()/n,exact[tie].sum(),v[tie].sum(),w[tie].sum()], dtype='d')

def summarize(count):
    s = dict(zip(FIELDS, map(float, count)))
    out = dict(n=int(s['N']), tie_fraction=s['tie_N']/s['N'], true_step_rms_norm=np.sqrt(s['uniform_child_sse']))
    for m in ('uniform', 'coord_random', 'min_abs', 'uniform_child'):
        err = s[m+'_sse']
        out[m] = dict(bit_exact=s[m+'_exact']/s['N'], norm=np.sqrt(err),
                      norm_over_step_rms=np.sqrt(err/s['uniform_child_sse']))
        if m != 'uniform_child':
            out[m]['bit_exact_on_ties'] = s[m+'_exact_on_ties']/s['tie_N'] if s['tie_N'] else None
    return out

def plurality(hub, reps, ref):
    combos = [c for n in (2,3,4) for c in combinations(range(4), n)]
    by_subset = np.zeros((len(combos), len(FIELDS)))
    by_child = np.zeros((4, 2))
    by_matrix, coverage = {}, {}
    for i,t in enumerate(PANEL):
        x, shape = get_sample([hub]+reps, t, SEED+100+i, ref)
        b, raw = x[0], x[1:]
        coverage[t] = dict(shape=shape, sampled=b.size)
        by_child[:,0] += (raw==b).sum(axis=1)
        by_child[:,1] += ((f32(raw).astype('d')-f32(b))**2).sum(axis=1)
        rnd = np.random.default_rng(SEED+200+i).random(b.size)
        a = np.stack([vote(raw[list(c)], b, rnd) for c in combos])
        by_subset += a
        by_matrix[t] = {k:summarize(a[[len(c)==k for c in combos]].mean(axis=0)) for k in (2,3,4)}
    total = by_subset[0,0]
    per = []
    for c, row in zip(combos, by_subset):
        s = summarize(row)
        s['children'] = [reps[i] for i in c]
        s['uniform_norm_over_each_step'] = [float(s['uniform']['norm']/np.sqrt(by_child[i,1])) for i in c]
        s['sufficient_statistics'] = dict(zip(FIELDS, row.tolist()))
        per.append(s)
    return dict(coverage=coverage, child_controls={r:dict(bit_exact=v[0]/total, norm=np.sqrt(v[1])) for r,v in zip(reps,by_child)},
                by_subset=per, by_k={k:summarize(by_subset[[len(c)==k for c in combos]].mean(axis=0)) for k in (2,3,4)}, by_matrix=by_matrix)

def basis(a, keep):
    """Rank and leading left singular vectors, cheaper-side Gram in float64."""
    g = a@a.T if a.shape[0] <= a.shape[1] else a.T@a
    lam, q = np.linalg.eigh(g)
    rank = int(np.count_nonzero(lam > 1e-12*lam[-1]))  # rel singular value > 1e-6
    n = min(keep,rank)
    q = q[:, -n:][:, ::-1].copy()
    if a.shape[0] > a.shape[1]:
        q = (a@q)/np.sqrt(lam[-n:][::-1])
    return q, rank

def energy(x):
    return float(np.einsum('ij,ij->', x, x))

def space_scores(q, test, oracle, diff, target2):
    coords = q.T@test
    # W1 - Q Q' diff as a parent estimate. Compute ||D1-Q Q'diff|| without huge residual arrays.
    pred = q.T@diff
    er = target2 + energy(pred) - 2*np.sum(coords*pred)
    return dict(overlap=energy(q.T@oracle)/q.shape[1], projected_energy=energy(coords)/target2,
                parent_residual_over_D1=float(np.sqrt(max(0,er)/target2)))

def subspace_test(hub, reps, ref):
    results = []
    for ti, t in enumerate(SUBSPACE):
        rng = np.random.default_rng(SEED+300+ti)
        mats=[]
        for r in [hub]+reps:
            x = tensor(r, t, ref.get(r,r))
            if not mats:
                m,n = x.shape
                perm = rng.permutation(n)
                width = n//2 if t in WIDE else 192
                ix = np.sort(perm[:width]), np.sort(perm[width:2*width])
            mats.append(tuple(np.ascontiguousarray(f32(x[:,cols]).astype('d')) for cols in ix))
        parent, kids = mats[0], mats[1:]
        pair = {}
        for i,j in combinations(range(4),2):
            diff = kids[i][0]-kids[j][0]
            pair[i,j] = basis(diff, 64)
        for i in range(4):
            j,k,h = [(i+s)%4 for s in (1,2,3)]
            dfit, test = (kids[i][a]-parent[a] for a in (0,1))
            diff = kids[i][1]-(kids[j][1]+kids[k][1])*0.5
            _, rank_d = basis(dfit,1)
            oracle,_ = basis(test,32)
            qraw,_ = basis(kids[i][0],32)
            a,ra=pair[tuple(sorted((i,j)))]; b,rb=pair[tuple(sorted((i,k)))]
            if ra==m and rb==m:
                joint_rank = m
            else:
                joint = np.concatenate([kids[i][0]-kids[j][0],kids[i][0]-kids[k][0]],axis=1)
                _, joint_rank = basis(joint,1)
            out = dict(matrix=t, original_shape=[m,n], fit_columns=width, heldout_columns=width,
                       W1=reps[i], W2=reps[j], W3=reps[k], placebo_child=reps[h],
                       rank_D1=rank_d, rank_D12=ra, rank_D13=rb, rank_concatenation=joint_rank,
                       intersection_dimension=ra+rb-joint_rank, ranks={})
            target2=energy(test)
            other=kids[h][1]-parent[1]
            row_perm=rng.permutation(m)
            for rank in (8,32):
                qa,qb=a[:,:2*rank],b[:,:2*rank]
                l,s,rt=np.linalg.svd(qa.T@qb,full_matrices=False)
                # Normalized bisectors of the most aligned pairs, i.e. the leading
                # eigenvectors of (Pa+Pb)/2, not an asserted literal intersection.
                q=(qa@l[:,:rank]+qb@rt.T[:,:rank])/np.sqrt(2+2*s[:rank])
                gold=oracle[:,:rank]
                scores = {label:space_scores(q0, test, gold, diff, target2) for label,q0 in
                          [('bisectors',q),('single_difference',a[:,:rank]),('one_raw_child_basis',qraw[:,:rank]),
                           ('row_permutation_null',q[row_perm])]}
                scores.update(oracle_energy=energy(gold.T@test)/target2,
                              placebo_D4_energy=energy(q.T@other)/energy(other), isotropic_expectation=rank/m,
                              top_principal_cosines=s[:rank].tolist(), uncorrected_child_ratio=1.)
                out['ranks'][rank]=scores
            results.append(out)
        print('column-space',hub[:6], t, flush=True)
    return results

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tier',choices=['both','full','strict'],default='both')
    parser.add_argument('--out',type=Path,default=ROOT/'results/Dither/reconstruction.json')
    args=parser.parse_args()
    start=time.monotonic()
    fam=read_json(ROOT/'data/families.json')['G12']
    candidates=sorted(r for r,v in fam['split'].items() if v in ('public','private') and r not in (*HIDDEN,fam['control']))
    out=dict(seed=SEED, numpy=np.__version__, scipy=scipy.__version__, assignment_masks=HIDDEN,
             method=dict(strict='2 hub clusters, 4 chains per hub supplied as counts. Average linkage on summed per-matrix mean-weight-norm-normalized squared distances (square root before clustering). Representative = smallest mean squared distance to same-cluster points outside own chain. Group identities assigned post hoc only for scoring.',
                         selection_tensors=SELECT, panel_sampling='seeded one row per block of 16 crossed with one column per block of 16; same 1/256 inclusion and coordinates for every repo; disjoint selection/evaluation tensors.',
                         mode='Raw uint16 plurality. uniform = exact expected match and squared error over uniform winning patterns; coord_random = one fixed uniform draw per coordinate, sorted winning patterns; min_abs = closest to 0 among winning patterns (unsigned pattern breaks equal magnitude).',
                         aggregation='by_k averages counts and SSE over all subsets, then takes ratios/square roots. norm is sampled-panel Frobenius norm, and uniform norm is root expected squared norm, not mean norm. Denominator = RMS norm of actual sampled hub-to-input-child increments (uniform_child).',
                         column_space='Original output-row axis. Fit/evaluation input columns disjoint, deterministic random split. rank tolerance 1e-6 of largest singular value. Compare leading r principal-vector bisectors of two rank-2r difference spaces to held-out top-r D1 via mean squared principal cosine and projected Frobenius energy. Rank-2r computed before alignment. Same coefficient estimator for all bases: Bhat=W1-QQ^T(W1-(W2+W3)/2). Raw child alone is W1 (ratio=1).'), tiers={})
    if args.tier in ('strict','both'):
        clusters, log=select_strict(candidates)
        groups,cost,labels=match_for_scoring(clusters)
        log.update(posthoc_cost=cost, posthoc_cluster_labels=labels, masked_before_selection=list(HIDDEN), excluded_known_base=fam['control'])
        out['strict_selection']=log
        out['tiers']['STRICT']={'inputs':groups}
    if args.tier in ('full','both'):
        prior=read_json(ROOT/'results/shared/g12_tree_prior.json')
        full={hub:sorted(e['child'] for e in prior['edges'] if e['parent']==hub) for hub in HIDDEN}
        out['tiers']['FULL']=dict(inputs=full, grouping='Oracle first-child groups from results/shared/g12_tree_prior.json (inferred reference tree).')
        if 'STRICT' in out['tiers']:
            # Evaluation only: compare already-frozen STRICT choices to next scored frontier.
            frontier={hub:sorted(e['child'] for e in prior['edges'] if e['parent'] in full[hub]) for hub in HIDDEN}
            out['posthoc_reference_frontier_check']={hub:dict(oracle=frontier[hub],n_matched=len(set(frontier[hub]) & set(groups[hub]))) for hub in HIDDEN}
    for tier, obj in out['tiers'].items():
        obj['hubs']={}
        for hub,reps in obj['inputs'].items():
            assert len(set(reps))==4 and hub not in reps
            if tier=='STRICT':
                assert set(reps)<=set(candidates)
            ref={r:candidates[0] for r in reps} if tier=='FULL' else {}
            print('voting',tier,hub[:6], [r[:6] for r in reps],flush=True)
            record=plurality(hub,reps,ref)
            record['subspace']=subspace_test(hub,reps,ref)
            obj['hubs'][hub]=record
    out['wall_seconds']=time.monotonic()-start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp=args.out.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    tmp.replace(args.out)
    print('wrote',args.out, 'seconds',out['wall_seconds'])

if __name__=='__main__':
    main()
