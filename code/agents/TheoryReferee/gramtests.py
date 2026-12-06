"""Pillar-2 referee tests computed from results/Superpose/g12_gram.npz only (no tensors)."""
import json, numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
R = '/home/ubuntu/studies/weight-genealogy-20261205/'
z = np.load(R + 'results/Superpose/g12_gram.npz')
ids = [s[:6] for s in z['ckpts']]; mod = z['module']; layer = z['layer']
G = z['gram']; N2 = z['norm2']; nel = z['n_elem']
tree = json.load(open(R + 'results/Superpose/tables/tree.json'))
edges = [(e['parent'][:6], e['child'][:6]) for e in tree['edges']]
edges += [('1332fa', h[:6]) for h in (tree['hubs'].values() if isinstance(tree['hubs'], dict) else tree['hubs'])]
ix = {n: i for i, n in enumerate(ids)}
def sel(name):
    proj = np.isin(mod, ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
    if name == 'all2d': return proj
    if name == 'embed': return mod == 'embed'
    if name.startswith('q'): return proj & (layer * 4 // 48 == int(name[1]))
    raise KeyError(name)
def stats(S):
    g = G[S].sum(0); n2 = N2[S].sum(0)
    # <W_i, W_j> from control-centred Gram and norms:  <Wi-W0, Wj-W0> = <Wi,Wj> - <Wi,W0> - <Wj,W0> + |W0|^2 ; <Wi,W0> = (|Wi|^2+|W0|^2-g_ii)/2
    w0 = (n2 + n2[0] - np.diag(g)) / 2
    K = g + w0[:, None] + w0[None, :] - n2[0]          # raw-weight Gram <W_i, W_j>
    D = np.zeros((len(edges), len(ids)))
    for k, (a, b) in enumerate(edges): D[k, ix[b]] = 1; D[k, ix[a]] = -1
    P = np.zeros_like(D)
    for k, (a, b) in enumerate(edges): P[k, ix[a]] = 1
    EG = D @ g @ D.T; L = np.sqrt(np.diag(EG)); C = EG / np.outer(L, L)
    rad = np.einsum('ki,ij,kj->k', D, K, P) / (L * np.sqrt(np.einsum('ki,ij,kj->k', P, K, P)))   # cos(d_e, W_parent)
    # centred radial: cos(d, W_mid) removes the +|d|/2|W| geometric term
    mid = (P + (P + D)) / 2
    radm = np.einsum('ki,ij,kj->k', D, K, mid) / (L * np.sqrt(np.einsum('ki,ij,kj->k', mid, K, mid)))
    return dict(C=C, L=L, rad=rad, radm=radm, rel=L / np.sqrt(n2[0]))
out = {}
names = [a + '>' + b for a, b in edges]
depth = {}
par = {b: a for a, b in edges}
for a, b in edges:
    d = 1; x = a
    while x in par and par[x] != '1332fa' and x != '1332fa': x = par[x]; d += 1
    depth[a + '>' + b] = 0 if a == '1332fa' else d
dep = np.array([depth[n] for n in names])
for S in ['all2d', 'q0', 'q1', 'q2', 'q3', 'embed']:
    st = stats(sel(S)); out[S] = {}
    print('==', S)
    for dd in [0, 1, 2, 3, 4]:
        m = dep == dd
        print(' depth', dd, 'n', m.sum(), 'rel step', st['rel'][m].mean().round(6), 'cos(d,W_mid): mean %.5f min %.5f max %.5f' % (st['radm'][m].mean(), st['radm'][m].min(), st['radm'][m].max()))
        out[S][f'depth{dd}'] = dict(rel=float(st['rel'][m].mean()), radm=st['radm'][m].tolist())
    # weight-decay null: cosine two otherwise-unrelated increments would share through a common -alpha*W component
    C = st['C']; rm = st['radm']
    for da, db in [(3, 3), (1, 3), (2, 3), (3, 4), (4, 4), (1, 1)]:
        ii = [(i, j) for i in np.flatnonzero(dep == da) for j in np.flatnonzero(dep == db) if i < j or da != db]
        # exclude same-chain pairs
        def chain(n):
            x = names[n].split('>')[1]
            while par[x] in par and par[par[x]] != '1332fa': x = par[x]
            return x if par[x] != '1332fa' else x
        def root(n):
            x = names[n].split('>')[1]
            while par.get(par[x], '1332fa') != '1332fa': x = par[x]
            return x
        ii = [(i, j) for i, j in ii if root(i) != root(j)]
        obs = np.array([C[i, j] for i, j in ii]); pred = np.array([rm[i] * rm[j] for i, j in ii])
        print('  depth pair', (da, db), 'n', len(ii), 'obs cos mean %.4f sd %.4f | radial-only prediction mean %.5f' % (obs.mean(), obs.std(), pred.mean()))
        out[S][f'pair{da}{db}'] = dict(n=len(ii), obs_mean=float(obs.mean()), obs_sd=float(obs.std()), radial_pred_mean=float(pred.mean()))
json.dump(out, open(R + 'results/TheoryReferee/gram_radial.json', 'w'), indent=1)
