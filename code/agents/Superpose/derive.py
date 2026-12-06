"""Tables 1-9 of specs/GramG12.md section B, pure numpy from results/Superpose/g12_gram.npz.
Usage: python derive.py [--check]   (--check: only the 2% reproduction of the 9-matrix prior)."""
import csv, json, sys
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[2]
RES = P / 'results/Superpose'; TAB = RES / 'tables'
Z = np.load(RES / 'g12_gram.npz')
ids = [str(x) for x in Z['ckpts']]; short = [i[:6] for i in ids]; IX = {s: k for k, s in enumerate(short)}
names = [str(x) for x in Z['tensors']]; module = np.array([str(x) for x in Z['module']]); layer = Z['layer']
gram = Z['gram']; norm2 = Z['norm2']; nch = Z['nchanged']; kurt = Z['kurt']; nel = Z['n_elem']
PRIOR = json.load(open(P / 'results/shared/g12_tree_prior.json'))
FAM = json.load(open(P / 'data/families.json'))['G12']
split = {i[:6]: FAM['split'][i] for i in FAM['members']}
PROJ = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
MATCH = [('7a7632', 'b46506'), ('910f15', '1b0600'), ('a94957', '9082a3'), ('ab8c9a', 'cb47cd')]
CTRL = 0


# ------------------------------------------------------------------ tensor sets
def sets():
    is2d = np.isin(module, PROJ)  # every >=2-dim non-embedding tensor of Gemma-3 is a projection
    nl = layer.max() + 1
    quart = np.where(layer >= 0, layer * 4 // nl, -1)
    S = {'all2d': is2d, 'embed': module == 'embed'}
    for m in sorted(set(module)):
        S[f'mod_{m}'] = module == m
    for q in range(4):
        S[f'q{q}'] = is2d & (quart == q)
    for m in PROJ:
        for q in range(4):
            S[f'{m}_q{q}'] = (module == m) & (quart == q)
    return {k: v for k, v in S.items() if v.any()}


SETS = sets()
GS = {k: gram[m].sum(0) for k, m in SETS.items()}
DEN = {k: np.sqrt(norm2[m, CTRL].sum()) for k, m in SETS.items()}


def vec(*terms):
    v = np.zeros(len(ids))
    for c, s in terms:
        v[IX[s]] += c
    return v


def edge(a, b):
    return vec((1, b), (-1, a))


def ip(G, e, f):
    return e @ G @ f


def cos(G, e, f):
    return ip(G, e, f) / np.sqrt(ip(G, e, e) * ip(G, f, f))


def dist(G):
    d = np.diag(G)
    return np.sqrt(np.maximum(d[:, None] + d[None] - 2 * G, 0))


def wcsv(path, header, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def fmt(x):
    return f'{x:.6g}' if isinstance(x, (float, np.floating)) else x


# ------------------------------------------------------------------ prior check
def check():
    sel = np.array([n in {f'model.layers.{L}.self_attn.{p}.weight' for L in (4, 16, 28, 40) for p in ('q_proj', 'k_proj')}
                    | {'model.layers.22.mlp.down_proj.weight'} for n in names])
    assert sel.sum() == 9, sel.sum()
    # prior convention (prior/an12b.py): mean over the 9 matrices of ||Wi-Wj|| / ||W_control||
    D = np.mean([dist(gram[t]) / np.sqrt(norm2[t, CTRL]) for t in np.flatnonzero(sel)], axis=0) * 1e3
    out = []
    for e in PRIOR['edges']:
        out.append((e['parent'][:6] + '>' + e['child'][:6], e['rel_step_x1e3'], D[IX[e['parent'][:6]], IX[e['child'][:6]]]))
    for h, v in PRIOR['hub_to_base_rel_x1e3'].items():
        out.append((h + '>ctrl', v, D[IX[h], CTRL]))
    h1, h2 = (PRIOR['hubs'][k][:6] for k in '12')
    out.append(('hub>hub', PRIOR['hub_to_hub_rel_x1e3'], D[IX[h1], IX[h2]]))
    worst = max(abs(b / a - 1) for _, a, b in out)
    for r in out:
        print(f'{r[0]:16s} prior {r[1]:7.3f} now {r[2]:7.3f} rel {r[2] / r[1] - 1:+.4f}')
    print('worst relative deviation', worst)
    return worst


# ------------------------------------------------------------------ tree
def build_tree():
    stu = list(range(1, len(ids)))
    D = dist(GS['all2d'])[np.ix_(stu, stu)]
    n = len(stu)
    # single linkage via MST over all students; family cut at largest gap among merge heights
    inT = [0]; best = D[0].copy(); par = np.zeros(n, int); mst = []
    while len(inT) < n:
        best[inT] = np.inf; j = int(np.argmin(best)); mst.append((par[j], j, D[par[j], j])); inT.append(j)
        upd = D[j] < best; best[upd] = D[j][upd]; par[upd] = j
    hs = np.sort([w for _, _, w in mst]); gaps = np.diff(hs); cut = (hs[np.argmax(gaps)] + hs[np.argmax(gaps) + 1]) / 2
    lab = list(range(n))
    def f(x):
        while lab[x] != x:
            x = lab[x]
        return x
    for a, b, w in mst:
        if w < cut:
            lab[f(a)] = f(b)
    fams = {}
    for k in range(n):
        fams.setdefault(f(k), []).append(stu[k])
    fams = sorted(fams.values(), key=lambda m: -len(m))
    Dfull = dist(GS['all2d'])
    edges, roots, famlist = [], [], []
    for mem in fams:
        root = min(mem, key=lambda k: Dfull[k, CTRL]); roots.append(root); famlist.append(mem)
        # Prim from the root gives an MST already oriented away from the root
        done = {root}; rest = set(mem) - done
        while rest:
            a, b = min(((a, b) for a in done for b in rest), key=lambda t: Dfull[t])
            edges.append((short[a], short[b])); done.add(b); rest.remove(b)
    return dict(cut_rel=cut, families=[[short[k] for k in m] for m in famlist], hubs=[short[r] for r in roots], edges=edges)


def children(edges):
    ch = {}
    for a, b in edges:
        ch.setdefault(a, []).append(b)
    return ch


def chains(tree):
    ch = children(tree['edges']); out = {}
    for h in tree['hubs']:
        for n1 in ch.get(h, []):
            c = [h, n1]
            while len(ch.get(c[-1], [])) == 1:
                c.append(ch[c[-1]][0])
            assert not ch.get(c[-1]), ('branching chain', c)
            out[n1] = c
    return out


def strict_tree(tree):
    inter = {s for s in short[1:] if split[s] == 'non-challenge'}
    par = {b: a for a, b in tree['edges']}
    edges = []
    for a, b in tree['edges']:
        if b in inter:
            continue
        while a in inter:
            a = par[a]
        edges.append((a, b))
    return dict(tree, edges=edges, families=[[s for s in m if s not in inter] for m in tree['families']]), inter


# ------------------------------------------------------------------ tables 3-5
def edge_list(tree):
    return [(a, b) for a, b in tree['edges']] + [(short[CTRL], h) for h in tree['hubs']]


def tables_345(tree, tag, first_pairs, chainpairs):
    E = edge_list(tree); lab = [f'{a}>{b}' for a, b in E]
    ch = chains(tree)
    fam_of = {s: i for i, m in enumerate(tree['families']) for s in m}
    for S, G in GS.items():
        M = np.array([[cos(G, edge(*e), edge(*f)) for f in E] for e in E])
        wcsv(TAB / f'{tag}edge_cos_{S}.csv', ['edge'] + lab, [[l] + [fmt(x) for x in r] for l, r in zip(lab, M)])
    # signal_by_S
    firsts = list(ch)  # first-step children
    hub = {n1: ch[n1][0] for n1 in firsts}
    matched = set(first_pairs)
    rows = []
    for S, G in GS.items():
        fs = lambda n: edge(hub[n], n)
        mc = [cos(G, fs(a), fs(b)) for a, b in first_pairs]
        un = [cos(G, fs(a), fs(b)) for a in firsts for b in firsts
              if fam_of[a] == 0 and fam_of[b] == 1 and (a, b) not in matched]
        mu, sd = np.mean(un), np.std(un, ddof=1)
        rows.append([S, fmt(np.mean(mc))] + [fmt(c) for c in mc] + [fmt(mu), fmt(sd), len(un), fmt((np.mean(mc) - mu) / sd)])
    wcsv(TAB / f'{tag}signal_by_S.csv', ['S', 'matched_mean'] + [f'cos_{a}_{b}' for a, b in first_pairs]
         + ['null_mean', 'null_sd', 'null_n', 'z'], rows)
    # chains
    G = GS['all2d']; den = DEN['all2d']
    nrm = lambda e: np.sqrt(ip(G, e, e)) / den
    steps12 = []
    for n1, c in ch.items():
        steps12.append((f'{c[0]}>{c[1]}', edge(c[0], c[1])))
        if len(c) > 2:
            steps12.append((f'{c[1]}>{c[2]}', edge(c[1], c[2])))
    def cross5(c, o):
        h, n1 = c[0], c[1]; hp, n1p = o[0], o[1]
        n2 = c[2] if len(c) > 2 else None; n2p = o[2] if len(o) > 2 else None
        r = []
        r.append(cos(G, edge(n1, n2), edge(hp, n1p)) if n2 else np.nan)
        r.append(cos(G, edge(h, n2), edge(hp, n2p)) if n2 and n2p else np.nan)
        r.append(cos(G, edge(h, n2), edge(hp, n1p)) if n2 else np.nan)
        r.append(cos(G, edge(h, n1), edge(hp, n1p)))
        return r
    c5 = ['cos(n2-n1,n1p-hp)', 'cos(n2-h,n2p-hp)', 'cos(n2-h,n1p-hp)', 'cos(n1-h,n1p-hp)']
    header = ['chain', 'nodes', 'matched_chain', 'matched_nodes'] + [f'step{k}' for k in range(1, 5)] + [f'cum{k}' for k in range(1, 5)] \
        + ['cos_step1_2', 'cos_step2_3', 'cos_step3_4'] + c5 + ['cos(n3-n2,x)_max', 'argmax'] \
        + [f'null{u}_{c}' for u in range(3) for c in ['chain'] + c5]
    rows = []
    for n1, c in ch.items():
        o = ch[chainpairs[n1]]
        st = [edge(c[k], c[k + 1]) for k in range(len(c) - 1)]
        r = [n1, '>'.join(c), o[1], '>'.join(o)]
        r += [fmt(nrm(st[k])) if k < len(st) else '' for k in range(4)]
        r += [fmt(nrm(edge(c[0], c[k + 1]))) if k + 1 < len(c) else '' for k in range(4)]
        r += [fmt(cos(G, st[k], st[k + 1])) if k + 1 < len(st) else '' for k in range(3)]
        r += [fmt(x) for x in cross5(c, o)]
        if len(c) > 3:
            v = [(cos(G, edge(c[2], c[3]), e), l) for l, e in steps12]
            m = max(v); r += [fmt(m[0]), m[1]]
        else:
            r += ['', '']
        others = [m for m in ch if fam_of[m] != fam_of[n1] and m != chainpairs[n1]]
        for m in others:
            r += [m] + [fmt(x) for x in cross5(c, ch[m])]
        rows.append(r)
    wcsv(TAB / f'{tag}chains.csv', header, rows)


def main():
    if '--check' in sys.argv:
        check(); return
    TAB.mkdir(parents=True, exist_ok=True)
    worst = check(); assert worst < 0.02, worst
    for S, G in GS.items():
        D = dist(G) / DEN[S]
        wcsv(TAB / f'dist_{S}.csv', ['ckpt'] + short, [[s] + [fmt(x) for x in r] for s, r in zip(short, D)])
    tree = build_tree()
    pe = {(e['parent'][:6], e['child'][:6]) for e in PRIOR['edges']}; ne = set(map(tuple, tree['edges']))
    D = dist(GS['all2d']) / DEN['all2d']
    tj = dict(tree, edges=[dict(parent=a, child=b, rel_step=D[IX[a], IX[b]]) for a, b in tree['edges']],
              control=short[CTRL], hub_to_control_rel={h: D[IX[h], CTRL] for h in tree['hubs']},
              diff_vs_prior=dict(only_new=sorted(map(list, ne - pe)), only_prior=sorted(map(list, pe - ne)),
                                 prior_hubs=[PRIOR['hubs'][k][:6] for k in '12']))
    json.dump(tj, open(TAB / 'tree.json', 'w'), indent=1, default=float)
    ch = chains(tree); fam_of = {s: i for i, m in enumerate(tree['families']) for s in m}
    # orient matched pairs family 0 -> family 1
    pairs = [(a, b) if fam_of[a] == 0 else (b, a) for a, b in MATCH]
    cp = {a: b for a, b in pairs}; cp.update({b: a for a, b in pairs})
    tables_345(tree, '', pairs, cp)
    E = edge_list(tree)
    # 6 nchanged
    rows = []
    for a, b in E:
        rows.append([f'{a}>{b}'] + [fmt(nch[m, IX[a], IX[b]].sum() / nel[m].sum()) for m in SETS.values()])
    wcsv(TAB / 'nchanged_edges.csv', ['edge'] + list(SETS), rows)
    # 7 kurtosis arrow (27 tree edges)
    m2 = SETS['all2d']; rows = []; kc = nc = 0
    for a, b in tree['edges']:
        frac = float(np.mean(kurt[m2, IX[b]] < kurt[m2, IX[a]]))
        dn = norm2[m2, IX[b]].sum() - norm2[m2, IX[a]].sum()
        kc += frac > 0.5; nc += dn > 0
        rows.append([f'{a}>{b}', fmt(frac), int(frac > 0.5), fmt(dn), int(np.sign(dn))])
    rows.append(['TOTAL_correct_of_%d' % len(tree['edges']), '', kc, '', nc])
    wcsv(TAB / 'kurtosis_arrow.csv', ['edge', 'frac_tensors_kurt_decreased', 'kurt_rule_correct', 'delta_norm2_all2d', 'sign_delta_norm2'], rows)
    # 8 dose
    par = {b: a for a, b in tree['edges']}
    def hubof(s):
        while s in par:
            s = par[s]
        return s
    rows = []
    for s in tree['hubs'] + sorted(x for x in short[1:] if split[x] != 'non-challenge' and x not in tree['hubs']):
        h = hubof(s)
        rows.append([s, split[s], h, fmt(D[IX[s], CTRL]), fmt(D[IX[s], IX[h]])])
    wcsv(TAB / 'dose_table.csv', ['ckpt', 'split', 'hub', 'rel_from_control_all2d', 'rel_from_hub_all2d'], rows)
    # 9 strict
    st, inter = strict_tree(tree)
    sch = chains(st)
    # strict first step of chain = old n2; pairs follow the full-tree chain pairing
    inv = {n1: c[2] for n1, c in ch.items() if len(c) > 2}
    spairs = [(inv[a], inv[b]) for a, b in pairs if a in inv and b in inv]
    scp = {a: b for a, b in spairs}; scp.update({b: a for a, b in spairs})
    assert set(sch) == set(scp), (set(sch), scp)
    tables_345(st, 'strict_', spairs, scp)
    json.dump(dict(edges=st['edges'], dropped=sorted(inter)), open(TAB / 'strict_tree.json', 'w'), indent=1)
    print('tables done', len(SETS), 'sets')


if __name__ == '__main__':
    main()
