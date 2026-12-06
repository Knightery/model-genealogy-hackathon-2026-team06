"""Score the second interval on each G12 hub branch (no labels used in fitting).

From the study root: .venv/bin/python agents/TheoryDecode/chain_dose.py
For the Superpose export add --gram results/Superpose/g12_gram.npz.
Use --out to keep multiple runs. The 8-row Markdown table goes to stdout.
"""
import argparse
import itertools
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
TREE = ROOT / 'results/shared/g12_tree_prior.json'
SCHEDULES = ('flat', 'linear', 'cosine')
HYPOTHESES = ('DOSE', 'NEW', 'NULL')


def load_grams(path, metric, tensor_set):
    mixed_reference = []
    if path is None:
        files = sorted((ROOT / 'prior').glob('mat12_*.npz'))
        if len(files) != 9:
            raise ValueError('Expected 9 prior tensor Grams')
        ids, names, gram, scale = None, [], [], []
        for f in files:
            with np.load(f, allow_pickle=False) as z:
                current = list(z['models'].astype(str))
                if ids is not None and ids != current:
                    raise ValueError(f'Inconsistent checkpoint order: {f}')
                ids = current
                gram.append(z['gram'].astype(float))
                scale.append(float(z['bnorm']) ** 2)
            names.append(f.stem.removeprefix('mat12_'))
        gram, scale = np.stack(gram), np.array(scale)
        source = 'prior/mat12_*.npz'
        metric = metric or 'balanced'
    else:
        # Both contracts are in circulation. Dispatch by named fields, never
        # infer axis order from shape (checkpoint and tensor counts can tie).
        with np.load(path, allow_pickle=False) as z:
            if 'ckpts' in z:
                ids, names = list(z['ckpts'].astype(str)), list(z['tensors'].astype(str))
                gram = z['gram'].astype(float, copy=False)
                present = z['has_control'].astype(bool)
                norm2 = z['norm2']
                # Relative units use the actual centering reference when the
                # control is unavailable. Student edge products are unaffected.
                scale = np.where(present, norm2[:, 0], norm2[:, 1])
                mixed_reference = [n for n, p in zip(names, present) if not p]
                gram = gram[:, 1:, 1:]; ids = ids[1:]
            else:
                ids, names = list(z['ids'].astype(str)), list(z['names'].astype(str))
                gram = z['gram'].astype(float, copy=False).transpose(2, 0, 1)
                ref = ids.index(str(z['reference'].item()))
                scale = z['norms'][ref].astype(float) ** 2
                if z['norms'].shape != (len(ids), len(names)) or gram[:, ref, :].any():
                    raise ValueError('Expected a reference-centered Superpose Gram and raw norms')
            if tensor_set in ('all2d','upper','embed'):
                if 'ndim' in z:
                    rank = z['ndim']
                else:
                    header = json.loads((ROOT / 'prior/base12_header.json').read_text())['h']
                    rank = [len(header[n.replace('model.', 'model.language_model.', 1)]['shape']) for n in names]
                keep = np.array([r >= 2 and n != 'model.embed_tokens.weight' for r, n in zip(rank, names)])
                if tensor_set=='upper': keep &= np.array([int(re.search(r'layers\.(\d+)',n)[1])>=24 if re.search(r'layers\.(\d+)',n) else False for n in names])
                if tensor_set=='embed': keep=np.array([n=='model.embed_tokens.weight' for n in names])
                gram, scale = gram[keep], scale[keep]
                names = [n for n, p in zip(names, keep) if p]
                mixed_reference = [n for n in mixed_reference if n in names]
        source = str(path)
        metric = metric or 'raw'
    if (len(set(ids)) != len(ids) or gram.shape != (len(names), len(ids), len(ids))
            or not np.isfinite(gram).all() or not np.isfinite(scale).all()
            or not np.allclose(gram, gram.transpose(0, 2, 1))):
        raise ValueError('Invalid Gram axes/values')
    if metric == 'balanced':
        if (scale <= 0).any():
            raise ValueError('Cannot normalize zero-norm reference tensors; use --metric raw')
        gram = gram / (len(names) * scale[:, None, None])
    else:
        gram = gram / scale.sum()
    return ids, names, gram, dict(path=source, metric=metric, tensor_count=len(names),
                                  tensor_set=tensor_set if path else 'nine_prior_matrices',
                                  missing_control_normalized_to_student=mixed_reference)


def branches(tree, ids):
    children = {}
    for e in tree['edges']:
        children.setdefault(e['parent'], []).append(e['child'])
    chains, incidence, groups = [], [], []
    for hub in tree['hubs'].values():
        group = []
        for child in sorted(children[hub]):
            group.append(len(chains))
            path, edges = [hub, child], []
            while path[-1] in children:
                nxt, = children[path[-1]]
                path.append(nxt)
            for a, b in zip(path, path[1:]):
                row = np.zeros(len(ids))
                row[ids.index(a)], row[ids.index(b)] = -1, 1
                edges.append(len(incidence)); incidence.append(row)
            chains.append(dict(path=path, edges=edges))
        groups.append(group)
    if [len(g) for g in groups] != [4, 4] or len(incidence) != 27:
        raise ValueError('Expected the 8 supplied chains with 27 edges')
    return chains, np.stack(incidence), groups


def cosines(G):
    n = np.sqrt(np.maximum(0, np.diag(G)))
    den = n[:, None] * n
    return np.divide(G, den, out=np.full_like(G, np.nan), where=den > 0), n


def pairing(cos, chains, groups):
    a, b = [[chains[i]['edges'][0] for i in g] for g in groups]
    rows, cols = linear_sum_assignment(-cos[np.ix_(a, b)])
    match = {}
    for i, j in zip(rows, cols):
        left, right = groups[0][i], groups[1][j]
        match[left] = right; match[right] = left
    return match


def records(cos, n, chains, groups, match):
    out = []
    for gi, group in enumerate(groups):
        for i in group:
            chain, twin = chains[i], chains[match[i]]
            a, b = chain['edges'][:2]; ref = twin['edges'][0]
            controls = {chains[j]['path'][1]: chains[j]['edges'][0]
                        for j in groups[1 - gi] if j != match[i]}
            xctrl = np.array([cos[a, c] for c in controls.values()])
            yctrl = np.array([cos[b, c] for c in controls.values()])
            stages = []
            for k, e in enumerate(chain['edges']):
                stages.append(dict(depth=k + 1, norm=n[e], cos_to_matched_first=cos[e, ref],
                                   cos_to_matched_same_depth=(cos[e, twin['edges'][k]]
                                                              if k < len(twin['edges']) else None)))
            out.append(dict(path=chain['path'], matched_first=twin['path'][1], stages=stages,
                            r=n[b] / n[a], c11=cos[a, ref], c21=cos[b, ref],
                            adjacent_cos=cos[b, a], controls=dict(zip(controls, yctrl)),
                            x=cos[a, ref] - xctrl.mean(), y=cos[b, ref] - yctrl.mean(),
                            matched_beats_all=bool(cos[b, ref] > yctrl.max())))
    return out


def learning_rates(schedule, steps):
    t = (np.arange(steps) + 0.5) / steps
    shape = {'flat': np.ones(steps), 'linear': 1 - t, 'cosine': (1 + np.cos(np.pi * t)) / 2,
             'warm_linear': np.where(t<.1,t/.1,(1-t)/.9),
             'warm_cosine': np.where(t<.1,t/.1,(1+np.cos(np.pi*(t-.1)/.9))/2)}[schedule]
    return 1e-4 * shape


@lru_cache(maxsize=None)
def kernel(schedule, n1=100, n2=100, beta=.9, reset=False, lam=.1):
    """Coefficients of each raw gradient, for the frozen-preconditioner model.

    At time t: theta_t = d_t theta_0 - sum_k h[k] P g_k. Momentum is bias
    corrected, and all previous coefficients shrink under decoupled decay.
    Subtract checkpoint coefficients, not just the later LR sums.
    """
    steps = n1 + n2
    h = np.zeros(steps); m = np.zeros(steps); d = 1.
    for i, eta in enumerate(learning_rates(schedule, steps)):
        if reset and i == n1:
            m.fill(0)
        age = i + 1 - (n1 if reset and i >= n1 else 0)
        m *= beta; m[i] = 1 - beta
        shrink = 1 - lam * eta
        h *= shrink; h += eta / (1 - beta ** age) * m
        d *= shrink
        if i == n1 - 1:
            h1 = h.copy(); d1 = d
    h2 = h - h1
    return dict(pre=h2[:n1].sum() / h1.sum(), post=h2[n1:].sum() / h1.sum(),
                diffusion=np.linalg.norm(h2) / np.linalg.norm(h1), decay1=d1-1, decay2=d-d1)


# Equal discrete masses (assumptions, not recovered hyperparameters).
DEFAULT = dict(schedules=SCHEDULES, a=(.5, .75, 1.), f=(.35, .65, .95),
               dose_rho=(.1, .3, .6, 1.), null_rho=(0.,), n1=100, n2=100,
               radial=(.05, .25), beta=.9, reset=False, lam=.1, sigma_log_r=.35, sigma_y_floor=.015)


def predictions(hyp, cfg):
    """Mixture component means in (log observed norm ratio, contrast slope)."""
    rh = {'DOSE': cfg['dose_rho'], 'NEW': (0.,), 'NULL': cfg['null_rho']}[hyp]
    values = []
    fracs = cfg['radial'] if cfg['lam'] else (0.,)
    for s, alpha, f, rho, b in itertools.product(cfg['schedules'], cfg['a'], cfg['f'], rh, fracs):
        k = kernel(s, cfg['n1'], cfg['n2'], cfg['beta'], cfg['reset'], cfg['lam'])
        u, v = k['pre'], k['post']
        opt_r2 = f * (u*u + v*v + 2*rho*u*v) + (1-f)*k['diffusion']**2
        # b is the fraction of first-interval true energy due to shrinking
        # theta_0 (not the decay of earlier updates, already included in h).
        radial_r = k['decay2']/k['decay1'] if b else 0.
        r = np.sqrt((1-b)*opt_r2 + b*radial_r**2)
        values.append((np.log(r/alpha), alpha*(u + rho*v)/r))
    return np.array(values).T


def score(r, x, y, cfg, sigma_ctrl, component='joint'):
    lls = []
    for hyp in HYPOTHESES:
        logr, slope = predictions(hyp, cfg)
        nr = -.5 * ((np.log(r) - logr) / cfg['sigma_log_r'])**2
        ang = -.5 * ((y - slope*x) / max(cfg['sigma_y_floor'], sigma_ctrl))**2
        ll = {'joint': nr + ang, 'norm': nr, 'cosine': ang}[component]
        lls.append(logsumexp(ll) - np.log(len(ll)))
    return np.array(lls)


def weights(ll):
    return dict(zip(HYPOTHESES, np.exp(ll - logsumexp(ll))))


def sensitivities():
    return {'reference': {}, **{s: {'schedules': (s,)} for s in SCHEDULES},
            'warmup_decay': {'schedules': ('warm_linear','warm_cosine')},
            **{f'reliability_{a}': {'a': (a,)} for a in (.2, .5, .75, 1.)},
            **{f'null_persistence_{r}': {'null_rho': (r,)} for r in (.1, .3, 1.)},
            'null_as_persistent_as_dose': {'null_rho': DEFAULT['dose_rho']},
            'unchanged_source_direction': {'dose_rho': (1.,)},
            'reset_momentum': {'reset': True}, 'slow_momentum': {'beta': .99},
            'no_weight_decay': {'lam': 0.}, 'tenfold_more_steps': {'n1': 1000, 'n2': 1000},
            'strong_radial_shrink': {'radial': (.5,)},
            'half_as_many_stage2_steps': {'n2': 50}, 'three_times_stage2_steps': {'n2': 300},
            'double_angle_scatter': {'sigma_y_floor': .030}, 'double_norm_scatter': {'sigma_log_r': .70}}


def validation(per_tensor, names, chains, groups, match, obs):
    # Keep topology fixed; learn the bijection WITHOUT the tested tensor group
    # or any second step. Zero-displacement held-out blocks carry no angle.
    labels = []
    for name in names:
        m = re.search(r'layers[._](\d+)', name)
        labels.append('layer' + m[1] if m else 'non_layer')
    total = per_tensor.sum(axis=0); folds = []
    for label in sorted(set(labels)):
        mask = np.array(labels) == label
        test = per_tensor[mask].sum(axis=0)
        train_c, _ = cosines(total - test)
        test_c, _ = cosines(test)
        if mask.all():
            continue
        pm = pairing(train_c, chains, groups)
        right = count = wins = 0
        for gi, g in enumerate(groups):
            refs = [chains[j]['edges'][0] for j in groups[1-gi]]
            for i in g:
                vals = test_c[chains[i]['edges'][1], refs]
                if not np.isfinite(vals).all():
                    continue
                j = groups[1-gi].index(pm[i]); wrong = np.delete(vals, j)
                count += 1; right += int(vals[j] > wrong.max()); wins += int((vals[j] > wrong).sum())
        folds.append(dict(group=label, tensors=int(mask.sum()), top1=right, valid=count,
                          pairwise_wins=wins, same_training_matches=sum(pm[i]==match[i] for i in groups[0])))
    # One joint permutation of the four branch IDs (the two directions share the
    # bijection); do not treat 8 rows or 24 control comparisons as independent.
    cos, _ = cosines(total); scores = []
    for perm in itertools.permutations(groups[1]):
        ds = []
        for i, j in zip(groups[0], perm):
            ai, bi = chains[i]['edges'][:2]; aj, bj = chains[j]['edges'][:2]
            ds.extend([cos[bi, aj], cos[bj, ai]])
        scores.append(float(np.mean(ds)))
    measured = np.mean([d['c21'] for d in obs]); ctrls = [v for d in obs for v in d['controls'].values()]
    return dict(folds=folds, top1=sum(f['top1'] for f in folds), valid=sum(f['valid'] for f in folds),
                pairwise_wins=sum(f['pairwise_wins'] for f in folds),
                off_diagonal_range=[min(ctrls), max(ctrls)], permutation_means=scores,
                permutations_ge_observed=sum(bool(v >= measured-1e-12) for v in scores),
                mean_matched=measured, mean_unmatched=np.mean(ctrls))


def bf16(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & np.uint32(0xffff0000)).view(np.float32)


def simulation(sigma_ctrl, reps=48, dim=512, seed=513):
    """Paired planted experiment. Full AdamW, changing second moment, bf16 saves.

    Each row is a separate toy branch, not an independent checkpoint measurement.
    NEW and NULL share the *same realized gradient stream* under two labelings.
    """
    rng = np.random.default_rng(seed)
    rand = lambda: rng.standard_normal((reps, dim), dtype=np.float32)
    eta = learning_rates('linear', 200)

    def evolve(state, mu, start, stop, noise):
        w, m, v = (a.copy() for a in state)
        for i in range(start, stop):
            g = mu + 3 * noise.standard_normal(w.shape, dtype=np.float32)
            m *= .9; m += .1*g
            v *= .999; v += .001*g*g
            w *= 1 - .1*eta[i]
            w -= eta[i] * (m/(1 - .9**(i+1))) / (np.sqrt(v/(1 - .999**(i+1))) + 1e-8)
        return w, m, v

    def initial(mu):
        start = .2 * rand(); zero = np.zeros_like(start)
        state = evolve((start, zero, zero), mu, 0, 100, rng)
        return state, bf16(state[0])-bf16(start)

    inner = lambda a, b: np.einsum('ij,ij->i', a, b)
    norm = lambda a: np.sqrt(inner(a, a))
    cs = lambda a, b: inner(a, b)/(norm(a)*norm(b))
    shared = rand(); a = .6*shared + .8*rand(); b = .6*shared + .8*rand()
    state, first = initial(a); _, ref = initial(b)
    controls = [initial(rand())[1] for _ in range(3)]
    contrast = lambda e: cs(e, ref)-np.mean([cs(e,c) for c in controls], axis=0)
    x = contrast(first); other = rand(); result = {}
    for hyp, mu in [('DOSE', a), ('NEW', other), ('NULL', other)]:
        end = evolve(state, mu, 100, 200, np.random.default_rng(seed+1))
        second = bf16(end[0])-bf16(state[0]); y = contrast(second); ratio = norm(second)/norm(first)
        lls = [score(r, xx, yy, DEFAULT, sigma_ctrl) for r, xx, yy in zip(ratio, x, y)]
        result[hyp] = dict(dose_over_new=sum(bool(ll[0] > ll[1]) for ll in lls),
                           median_r=float(np.median(ratio)), median_y=float(np.median(y)),
                           median_log_LD_LN=float(np.median([l[0]-l[1] for l in lls])))
    return dict(seed=seed, trials_per_case=reps, dimension=dim, median_first_contrast=float(np.median(x)), cases=result)


def markdown_table(ds):
    lines = ['| Hub / first child → second child | ‖e₁‖ × 10³ | ‖e₂‖ × 10³ | r | c₁₁ | c₂₁ | max wrong c₂₁ | Lᴅ | Lɴᴇᴡ | Lɴᴜʟʟ |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for d in ds:
        p = d['path']; norms = [s['norm']*1e3 for s in d['stages'][:2]]
        nums = [*norms, d['r'], d['c11'], d['c21'], max(d['controls'].values()), *d['relative_likelihood'].values()]
        lines.append(f'| `{p[0][:6]}` / `{p[1][:6]}` → `{p[2][:6]}` | ' + ' | '.join(f'{v:.3f}' for v in nums) + ' |')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gram', type=Path, help='Superpose gram.py NPZ; default: published nine prior tensor Grams')
    ap.add_argument('--metric', choices=('balanced', 'raw'), help='default balanced for nine Grams, raw for full Gram')
    ap.add_argument('--set', choices=('all2d', 'all','upper','embed'), default='all2d', help='tensor set for --gram; all2d excludes embedding')
    ap.add_argument('--out', type=Path, default=ROOT / 'results/TheoryDecode/chain_dose.json')
    args = ap.parse_args()
    tree = json.loads(TREE.read_text()); ids, names, gs, provenance = load_grams(args.gram, args.metric, args.set)
    chains, E, groups = branches(tree, ids); per_tensor = E @ gs @ E.T
    cos, n = cosines(per_tensor.sum(axis=0)); match = pairing(cos, chains, groups)
    obs = records(cos, n, chains, groups, match)
    # RMS within-row residual of incorrect templates; multiply by sqrt(1+1/3)
    # for a fresh independent draw minus the mean of three. The floor absorbs
    # unmodeled family/capability variation; it is not a measured standard error.
    wrong = np.array([list(d['controls'].values()) for d in obs])
    sigma_ctrl = np.sqrt((4/3)*np.mean(np.var(wrong, ddof=1, axis=1)))
    variants = sensitivities()
    for d in obs:
        args0 = (d['r'], d['x'], d['y'])
        d['sensitivity'] = {key: weights(score(*args0, DEFAULT | delta, sigma_ctrl)) for key, delta in variants.items()}
        ll = score(*args0, DEFAULT, sigma_ctrl)
        d.update(relative_likelihood=weights(ll), log_LD_LNEW=ll[0]-ll[1],
                 norm_only=weights(score(*args0, DEFAULT, sigma_ctrl, 'norm')),
                 cosine_only=weights(score(*args0, DEFAULT, sigma_ctrl, 'cosine')))
    result = dict(target='second edge vs first on fixed oriented prior tree; rows correlated',
                  data=provenance, tree='results/shared/g12_tree_prior.json (topology only)',
                  prior_assumptions=DEFAULT, sensitivity_overrides=variants, sigma_control=sigma_ctrl,
                  kernels={s:kernel(s) for s in SCHEDULES}, chains=obs,
                  measured_validation=validation(per_tensor, names, chains, groups, match, obs),
                  strict=dict(first_endpoints_missing=sum(tree['nodes'][c['path'][1]]['split']=='non-challenge' for c in chains),
                              status='individual e1,e2 unobservable; strict chain odds not identifiable'),
                  planted_simulation=simulation(sigma_ctrl))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(markdown_table(obs))


if __name__ == '__main__':
    main()
