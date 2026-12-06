"""Pillar-3 referee: run TheoryDecode's decoder (unchanged code, imported) on synthetic Grams with PLANTED truth,
well specified and misspecified.  Synthetic vectors only; the real tree is used as a wiring diagram, the real
keys/cosines are not used as evidence.  Output: results/TheoryReferee/decode_attack.json
"""
import sys, json, numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
R_ = '/home/ubuntu/studies/weight-genealogy-20261205/'
sys.path.insert(0, R_ + 'agents/TheoryDecode')
import geometry as geo, decoder as dec
CAP, TEA, S, MAN = geo.CAP, geo.TEA, geo.S, geo.MAN
nC = len(CAP); DOSES = (50, 100, 250)
cell = lambda t, c: TEA.index(t) * nC + CAP.index(c)

base = geo.load_geometry(full=True)
E = base['edges']; depth = base['depth']; paths = base['paths']; hubidx = base['hub']
child_edge = {c: i for i, (p, c) in enumerate(E)}
pubs = list(base['keys'])
scored = [n for n in paths if 'henryac/' + n in MAN['students']]
private = [n for n in scored if n not in base['keys'] and paths[n]]
hubs_e = [i for i in range(len(E)) if depth[i] == 1]
chains = {}                       # first-step edge -> ordered list of edges below it
for n, p in paths.items():
    if len(p) >= 2: chains.setdefault(p[1], set()).update(p[1:])
chains = {k: sorted(v, key=lambda e: depth[e]) for k, v in chains.items()}
real_matched = base['matched']    # wiring only: which chains are partners across families
partner = {}
for a, b in real_matched: partner[a] = b; partner[b] = a
pub_first = [paths[n][1] for n in pubs]

def sources(rng, D, lam):
    lt, lc, li = lam
    T = rng.standard_normal((len(TEA) + 1, D)) / np.sqrt(D); C = rng.standard_normal((nC, D)) / np.sqrt(D)
    I = rng.standard_normal((S, D)) / np.sqrt(D)
    return np.stack([np.sqrt(lt) * T[s // nC] + np.sqrt(lc) * C[s % nC] + np.sqrt(li) * I[s] for s in range(S)])

def plant(scn, rng):
    """Return X (E x S true doses) and per-edge signal mixture M (E x S), flags for none edges."""
    X = np.zeros((len(E), S)); M = np.zeros((len(E), S)); anon = {}
    K = [[cell('beam', 'reasoning'), cell('beam', 'math'), cell('inkling', 'IF'), cell('inkling', 'agentic')],
         [cell('muse', 'reasoning'), cell('large', 'math'), cell('large', 'IF'), cell('large', 'agentic')]]
    if scn == 'W':            # drawn from the decoder's own prior (singletons after the hub, independent edges)
        for k, h in enumerate(hubs_e):
            act = rng.random(S) < .15; X[h] = act * rng.choice([50, 100, 150, 200, 250], S); M[h] = X[h]
        for e in range(len(E)):
            if depth[e] == 1: continue
            u = rng.random()
            if u < .60: s = rng.integers(S); X[e, s] = rng.choice(DOSES); M[e, s] = 1
            elif u < .85: anon[e] = ('anon', int(rng.integers(nC)))
        return X, M, anon
    # M-scenarios: hubs carry the four 250M cells; ONE optimiser run per two saves ("job")
    for k, h in enumerate(hubs_e):
        if scn == 'M7': continue
        X[h, K[k]] = 250
        if scn == 'M6': X[h, K[k][2]] = 0          # the IF cell is not in the hub
        M[h] = X[h]
    used = set(K[0] + K[1])
    job1 = {}
    for a, b in real_matched:
        if a in pub_first or b in pub_first: s = cell('maverick', 'IF'); n = 100
        else:
            s = rng.choice([x for x in range(S) if x not in used]); n = rng.choice(DOSES)
        used.add(int(s)); job1[a] = job1[b] = (int(s), n)
    for first, es in chains.items():
        s, n = job1[first]
        j1 = [e for e in es if depth[e] in (2, 3)]; j2 = [e for e in es if depth[e] >= 4]
        if scn in ('M6', 'M7') and first in pub_first:
            k = pub_first.index(first); fam = [i for i, h in enumerate(hubs_e) if hubidx[first] == h][0]
            if scn == 'M6':   # first save: maverick IF 100; tail: the family's own IF teacher at 250
                X[j1[0], s] = n; M[j1[0], s] = 1; X[j1[1], K[fam][2]] = 250; M[j1[1], K[fam][2]] = 1
            else:             # whole key trained as one mixture in this job
                for e, f in zip(j1, [.8, .2]):
                    X[e, K[fam]] = 250 * f; X[e, s] = n * f; M[e] = X[e]
        elif scn == 'M5':       # NEW at the second save: second edge carries a different listed source
            X[j1[0], s] = n; M[j1[0], s] = 1
            if len(j1) > 1:
                s2 = rng.choice([x for x in range(S) if x not in used]) if first not in pub_first else None
                if s2 is None: X[j1[1], s] = 0     # public chains keep their key
                else: X[j1[1], int(s2)] = rng.choice(DOSES); M[j1[1], int(s2)] = 1
        else:
            fr = [.8, .2][:len(j1)]; fr = np.array(fr) / sum(fr)
            for e, f in zip(j1, fr): X[e, s] = n * f; M[e, s] = 1
        if j2 and scn not in ('M2',):
            s2 = int(rng.choice([x for x in range(S) if x not in used])); used.add(s2); n2 = rng.choice(DOSES)
            fr = np.array([.6, .4][:len(j2)]); fr = fr / fr.sum()
            for e, f in zip(j2, fr): X[e, s2] = n2 * f; M[e, s2] = 1
    return X, M, anon

def synth(scn, seed, D=40000):
    rng = np.random.default_rng(seed)
    lam = {'W': (.18, .57, .25), 'M1': (.18, .57, .25), 'M2': (.18, .57, .25), 'M3': (.02, .88, .10), 'M4': (.57, .18, .25), 'M5': (.18, .57, .25), 'M6': (.18, .57, .25), 'M7': (.18, .57, .25)}[scn]
    X, M, anon = plant(scn, rng)
    V = sources(rng, D, lam); A = rng.standard_normal((nC, D)) / np.sqrt(D)
    amp = np.select([depth == 1, depth == 2, depth == 3], [.45, .54, .085], default=.07)
    if scn != 'W': amp = np.where(depth >= 4, .30, amp)   # a later job repeats as well as a first job would; nothing to match it to
    Y = np.zeros((len(E), D))
    for e in range(len(E)):
        sig = M[e] @ V
        if e in anon: sig = np.sqrt(.75) * A[anon[e][1]] + np.sqrt(.25) * rng.standard_normal(D) / np.sqrt(D)
        nz = rng.standard_normal(D) / np.sqrt(D)
        ns = np.linalg.norm(sig)
        Y[e] = (amp[e] * sig / ns if ns > 0 else 0) + np.sqrt(1 - (amp[e] ** 2 if ns > 0 else 0)) * nz
    # mid-run save artefact: negative product between first and second save of a job
    for e in range(len(E)):
        if depth[e] == 2:
            eps = .22 * rng.standard_normal(D) / np.sqrt(D); Y[e] += eps
            for f in range(len(E)):
                if E[f][0] == E[e][1]: Y[f] -= eps * base['L'][e] / base['L'][f] * .45
    G = Y @ Y.T; Ln = np.sqrt(np.diag(G)); Rm = G / np.outer(Ln, Ln)
    d = dict(base); d['R'] = Rm
    h = hubs_e; first = np.where(depth == 2)[0]
    f1, f2 = ([j for j in first if hubidx[j] == i] for i in h)
    a, b = linear_sum_assignment(-Rm[np.ix_(f1, f2)]); d['matched'] = [(f1[i], f2[j]) for i, j in zip(a, b)]
    d['keys'] = {n: np.rint(X[paths[n]].sum(0)).astype(int) for n in pubs}
    truth = {n: X[paths[n]].sum(0) > 0 for n in private}
    return d, truth

def decode(d, seed, particles=1024, reps=2):
    blocks, groups, _ = dec.blocks_for(d)
    ss = iter(np.random.SeedSequence(seed).spawn(2 * reps + 1)); runs = []; zs = []
    for cf in [False, True]:
        uni, pair = dec.potentials(d, blocks, cf)
        for _ in range(reps):
            st, z, ef = dec.smc(blocks, groups, uni, pair, particles, np.random.default_rng(next(ss))); runs.append(st); zs.append(z)
    _, cells, _ = dec.summaries(d, blocks, runs, softmax(zs))
    prior, _, _ = dec.smc(blocks, groups, None, None, particles * reps, np.random.default_rng(next(ss)), False)
    _, pc, _ = dec.summaries(d, blocks, [prior], [1])
    get = lambda cc, n: np.array([cc['henryac/' + n][c][t]['p'] for t in TEA for c in CAP])
    return {n: get(cells, n) for n in private}, {n: get(pc, n) for n in private}

def score(P, T):
    p = np.concatenate([P[n] for n in private]); t = np.concatenate([T[n] for n in private]).astype(float)
    pc = np.clip(p, 1e-3, 1 - 1e-3)
    bins = [0, .05, .2, .5, .8, .95, 1.0001]; cal = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi); cal.append((int(m.sum()), float(t[m].sum())))
    return dict(brier=float(np.mean((p - t) ** 2)), logloss=float(-np.mean(t * np.log(pc) + (1 - t) * np.log(1 - pc))),
                p_on_true=float(p[t == 1].mean()) if t.sum() else None, p_on_false=float(p[t == 0].mean()),
                conf_wrong=int(((p >= .8) & (t == 0)).sum() + ((p <= .05) & (t == 1)).sum()), n=int(len(p)), n_true=int(t.sum()), cal=cal)

if __name__ == '__main__':
    nrep = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    out = {}
    for scn in ['W', 'M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7']:
        rows = []
        for r in range(nrep):
            try:
                d, T = synth(scn, 1000 + r); P, Q = decode(d, 77 + r)
            except Exception as ex:
                rows.append(dict(error=repr(ex)[:200])); continue
            rows.append(dict(post=score(P, T), prior=score(Q, T)))
        ok = [x for x in rows if 'post' in x]
        agg = lambda k, w: float(np.mean([x[w][k] for x in ok])) if ok else None
        cal = np.sum([[c for c in x['post']['cal']] for x in ok], axis=0) if ok else []
        out[scn] = dict(n_worlds=len(ok), n_err=len(rows) - len(ok), errors=[x['error'] for x in rows if 'error' in x][:2],
                        brier_post=agg('brier', 'post'), brier_prior=agg('brier', 'prior'), logloss_post=agg('logloss', 'post'), logloss_prior=agg('logloss', 'prior'),
                        p_true_post=agg('p_on_true', 'post'), p_true_prior=agg('p_on_true', 'prior'), p_false_post=agg('p_on_false', 'post'), p_false_prior=agg('p_on_false', 'prior'),
                        conf_wrong_post=agg('conf_wrong', 'post'), conf_wrong_prior=agg('conf_wrong', 'prior'), wins=int(sum(x['post']['brier'] < x['prior']['brier'] for x in ok)),
                        ) if False else dict(
                        n_worlds=len(ok), n_err=len(rows) - len(ok), errors=[x['error'] for x in rows if 'error' in x][:2],
                        brier_post=agg('brier', 'post'), brier_prior=agg('brier', 'prior'), logloss_post=agg('logloss', 'post'), logloss_prior=agg('logloss', 'prior'),
                        p_true_post=agg('p_on_true', 'post'), p_true_prior=agg('p_on_true', 'prior'), p_false_post=agg('p_on_false', 'post'), p_false_prior=agg('p_on_false', 'prior'),
                        conf_wrong_post=agg('conf_wrong', 'post'), conf_wrong_prior=agg('conf_wrong', 'prior'), wins=int(sum(x['post']['brier'] < x['prior']['brier'] for x in ok)),
                        calibration=[dict(bin=f'[{lo},{hi})', n=int(c[0]), frac_true=(float(c[1] / c[0]) if c[0] else None)) for (lo, hi), c in zip(zip([0, .05, .2, .5, .8, .95], [.05, .2, .5, .8, .95, 1]), cal)])
        print(scn, json.dumps(out[scn]), flush=True)
    json.dump(out, open(R_ + 'results/TheoryReferee/decode_attack.json', 'w'), indent=1)
