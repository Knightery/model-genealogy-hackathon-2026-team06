"""Recover a two-component MST forest from checkpoint distances, then contrast its edges."""
from itertools import permutations
import json
from pathlib import Path
import re

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/Superpose'


def cos(g):
    mag = np.sqrt(np.maximum(np.diag(g), 0))
    den = np.outer(mag, mag)
    return np.divide(g, den, where=den>0, out=np.full_like(g,np.nan))


def layout(d):
    tree = minimum_spanning_tree(d[1:,1:]).toarray(); tree += tree.T.copy()
    i,j = np.unravel_index(tree.argmax(), tree.shape)
    gap = tree[i,j]; tree[i,j] = tree[j,i] = 0
    assert connected_components(tree)[0] == 2
    # Display family with the numerically larger hub ID first (arbitrary convention).
    root_idx = np.where((tree>0).sum(1) >= 3)[0]
    assert len(root_idx)==2 and np.all((tree[root_idx]>0).sum(1)==4), (tree>0).sum(1)
    paths=[]
    for root in root_idx[::-1]:
        branches=[]
        for first in np.flatnonzero(tree[root]):
            path=[root,first]
            while True:
                nxt = [x for x in np.flatnonzero(tree[path[-1]]) if x!=path[-2]]
                if not nxt: break
                assert len(nxt)==1
                path.append(nxt[0])
            branches.append([x+1 for x in path])
        paths.append(branches)
    return paths, float(gap), float(tree.max()), [int(i)+1,int(j)+1]


def analyze(data, strict):
    manifest = json.loads((ROOT/'data/challenge.json').read_text())['students']
    keep = [i for i,r in enumerate(data['ids']) if not strict or 'henryac/'+r in manifest]
    ids = data['ids'][keep].tolist(); names = data['names'].tolist()
    G = data['gram'][keep][:,keep]; g = G.sum(2); norms = data['norms'][keep]
    delta = np.sqrt(np.maximum(0,np.add.outer(g.diagonal(),g.diagonal())-2*g))
    paths, gap, maxintra, bridge = layout(delta)
    roots=[br[0][0] for br in paths]
    edges=[(a,b) for br in paths for path in br for a,b in zip(path,path[1:])]
    E=np.array([np.eye(len(ids))[b]-np.eye(len(ids))[a] for a,b in edges]); EC=cos(E@g@E.T)
    first=[edges.index((p[0],p[1])) for br in paths for p in br]; F=E[first]
    firstcos=lambda mat: cos(F@mat@F.T)[:4,4:]
    orders=np.array(list(permutations(range(4))))
    def score(M): return np.array([np.mean(M[np.arange(4),p]) for p in orders])
    M=firstcos(g); score_all=score(M); match=orders[score_all.argmax()]; pos=np.eye(4,dtype=bool)[match]
    def describe(vals):
        v=vals[np.isfinite(vals)]
        return dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),min=float(v.min()),max=float(v.max())) if len(v) else dict(n=0)
    def stats(mask):
        sm=G[:,:,mask].sum(2); sub=firstcos(sm)
        return {'n_tensors':int(mask.sum()),'matched':describe(sub[pos]),'mismatched':describe(sub[~pos]),'row_top1':sum(int(np.all(np.isfinite(row)) and np.argmax(row)==m) for row,m in zip(sub,match)), 'matched_dot':float(np.diag((F@sm@F.T)[:4,4:][:,match]).sum())}
    module=np.array([n.split('.')[-2] if n.endswith('.weight') else n.split('.')[-1] for n in names]); layers=np.array([int(v.group(1)) if (v:=re.search(r'\.layers\.(\d+)\.',n)) else -1 for n in names]); band=np.select([layers<0,layers<16,layers<32],['unlayered','0-15','16-31'],default='32-47'); prior9=np.array([n=='model.layers.22.mlp.down_proj.weight' or n in {f'model.layers.{l}.self_attn.{m}_proj.weight' for l in [4,16,28,40] for m in 'qk'} for n in names]); assert prior9.sum()==9
    train=(layers>=0)&(layers%2==0); test=(layers%2==1)&(layers>=0); frozen=orders[score(firstcos(G[:,:,train].sum(2))).argmax()]; testscore=score(firstcos(G[:,:,test].sum(2))); k=np.flatnonzero(np.all(orders==frozen,axis=1))[0]
    ct=minimum_spanning_tree(delta).toarray(); ct+=ct.T.copy()
    result={'tier':'strict' if strict else 'full','ids':ids,'control':ids[0],'hubs':[ids[h] for h in roots], 'chains':[[[ids[x] for x in p] for p in br] for br in paths], 'edges':[[ids[a],ids[b]] for a,b in edges], 'edge_cosine':EC.tolist(),'match':match.tolist(),'cosine_first':M.tolist(),'first_stats':stats(np.ones(len(names),bool)), 'module':{m:stats(module==m) for m in sorted(set(module))},'band':{b:stats(band==b) for b in sorted(set(band))},'module_band':{m+'/'+b:stats((module==m)&(band==b)) for m in sorted(set(module)) for b in sorted(set(band)) if np.any((module==m)&(band==b))},'tensor_heldout_match':{'train':'even-numbered layers only','test':'odd-numbered layers only','match':frozen.tolist(),'test_mean_cos':testscore[k],'shuffled_ge_count':int(np.sum(testscore>=testscore[k]-1e-12)),'n_assignments':len(orders)}, 'cluster':{'removed_bridge':[ids[x] for x in bridge],'bridge_L2':gap,'max_internal_L2':maxintra,'control_MST_neighbors':[ids[i] for i in np.flatnonzero(ct[0])],'closest_to_control_in_each_group':[ids[min({n for p in br for n in p},key=lambda n:delta[n,0])] for br in paths]},'hub_cos':float(cos(g)[roots[0],roots[1]]),'hub_norms':[delta[h,0] for h in roots], 'rel_to_base_x1e3':[1e3*delta[h,0]/np.linalg.norm(norms[0]) for h in roots],'rel_between_hubs_x1e3':1e3*delta[tuple(roots)]/np.linalg.norm(norms[0]),'step_norms':[delta[a,b] for a,b in edges]}
    if not strict:
        old=json.loads((ROOT/'results/shared/g12_tree_prior.json').read_text()); oldorder=old['edge_cosine']['order']; pnames=[ids[a][:6]+'>'+ids[b][:6] for a,b in edges]; same=set(oldorder)&set(pnames); so=[s for s in oldorder if s in same]; ix=[pnames.index(s) for s in so]; ix0=[oldorder.index(s) for s in so]; pairs=np.triu_indices(len(so),1); C0=np.array(old['edge_cosine']['matrix'])[np.ix_(ix0,ix0)][pairs]; value=lambda cm: cm[np.ix_(ix,ix)][pairs]; c9=value(cos(E@G[:,:,prior9].sum(2)@E.T)); v=value(EC)
        result['prior_comparison']={'n_directed_edges_same':len(same),'n_prior_edges':len(oldorder),'n_edge_pairs':len(v),'nine_tensor_max_abs_delta_vs_published':float(np.max(abs(c9-C0))), 'full_vs_prior_r':float(np.corrcoef(v,C0)[0,1]),'full_vs_prior_max_abs_delta':float(np.max(abs(v-C0))), 'heldout657':stats(~prior9),'nine':stats(prior9),'matched_pairs_same':sum(tuple(sorted((ids[paths[0][i][1]][:6],ids[paths[1][j][1]][:6]))) in {tuple(sorted(p[:2])) for p in old['matched_first_steps']} for i,j in enumerate(match))}
    tag='_strict' if strict else ''; (OUT/f'geometry{tag}.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n'); print(tag or 'full',result['first_stats'], result['hubs'], flush=True)


if __name__=='__main__':
    with np.load(OUT/'g12_gram.npz') as data:
        analyze(data, True); analyze(data, False)
