"""Numerical checks for ident_section.md. Run with the project .venv; no checkpoints/API."""
from collections import Counter
from itertools import permutations, product
from math import factorial, prod
from pathlib import Path
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAPS = ('reasoning', 'math', 'IF', 'agentic')


def load(relative):
    return json.loads((ROOT / relative).read_text())


def key_stabilizer(Y):
    """Y[k,t,c]; for each cap permutation, count compatible teacher bijections."""
    def profiles(A):
        return Counter(tuple(A[:, t, :].flat) for t in range(A.shape[1]))

    sigs = profiles(Y)
    cap_perms = [p for p in permutations(range(len(CAPS))) if profiles(Y[:, :, p]) == sigs]
    teacher_multiplicity = prod(factorial(m) for m in sigs.values())
    return dict(allowed_cap_permutations=len(cap_perms),
                teacher_permutations_per_allowed_cap=teacher_multiplicity,
                stabilizer_order=len(cap_perms) * teacher_multiplicity)


def public_data():
    manifest = load('data/challenge.json')['students']
    teachers = sorted(next(iter(manifest.values()))['teachers'])
    assert all(set(e['teachers']) == set(teachers) for e in manifest.values())
    keys = {}
    for file in sorted((ROOT / 'data/keys').glob('*.json')):
        data = json.loads(file.read_text())
        y = np.array([[data['token_ground_truth'][c][t] for c in CAPS] for t in teachers])
        present = np.array([[data['ground_truth'][c][t] for c in CAPS] for t in teachers])
        assert np.array_equal(y > 0, present) and 'henryac/' + file.stem in manifest
        keys[file.stem] = y

    families, report = load('data/families.json'), {}
    for f, info in families.items():
        scored = set(info['split']) & {s.split('/')[-1] for s in manifest}
        ids = sorted(scored & set(keys))
        Y = np.array([keys[i] for i in ids]).reshape(len(ids), len(teachers), len(CAPS))
        assert set(ids) == set(info['public_keys_Mtok'])
        report[f] = dict(scored=len(scored), keyed=len(ids),
                         key_rank=int(np.linalg.matrix_rank(Y.reshape(len(ids), -1))) if ids else 0,
                         nonzero_cells={i[:6]: int(np.count_nonzero(keys[i])) for i in ids},
                         **key_stabilizer(Y))
    report['joint'] = key_stabilizer(np.stack(list(keys.values())))
    return teachers, keys, report


def g12_counts(teachers, keys):
    tree = load('results/shared/g12_tree_prior.json')
    base = tree['base']
    parent = {e['child']: e['parent'] for e in tree['edges']}
    parent.update({v: base for v in tree['hubs'].values()})
    nodes = list(parent)  # each child names one augmented edge, including both hub deltas
    ids = sorted(set(nodes) & set(keys))
    P = np.zeros((len(ids), len(nodes)), int)
    for row, key in enumerate(ids):
        node = key
        while node != base:
            P[row, nodes.index(node)] = 1
            node = parent[node]
    assert P.shape == (2, 29) and P.sum(axis=1).tolist() == [3, 3]
    assert np.max(P.sum(axis=0)) == 1

    # Outside the post-hub edge class, the two hub rows may be arbitrary residual mixtures.
    # Enumerate ordered pure post-hub choices [null, or (cell,dose)]; keys pin hub residuals.
    S = len(teachers) * len(CAPS)
    unit = np.eye(S, dtype=int)
    alphabet = np.concatenate([np.zeros((1, S), int)] + [d * unit for d in (50, 100, 250)])
    sums = alphabet[:, None, :] + alphabet[None, :, :]
    masks = [(sums <= keys[i].ravel()).all(axis=-1) for i in ids]
    per_path = [int(mask.sum()) for mask in masks]
    off_key_edges = len(tree['edges']) - 4
    shared = np.flatnonzero(np.all([keys[i].ravel() > 0 for i in ids], axis=0))
    same_source_count = 0
    for a, b in product(range(1, len(alphabet)), repeat=2):
        if alphabet[a].argmax() == alphabet[b].argmax():
            same_source_count += int(masks[0][a].sum() * masks[1][b].sum())
    cos = tree['edge_cosine']
    stages = [[i for i, e in enumerate(cos['order']) if e.startswith(hub[:6] + '>')]
              for hub in tree['hubs'].values()]
    left, right = stages
    C = np.array(cos['matrix'])
    matches = sorted([(sum(C[i, j] for i, j in zip(left, perm)), perm)
                      for perm in permutations(right)], reverse=True)
    best_score, best = matches[0]
    first_matches = [[cos['order'][i], cos['order'][j], float(C[i, j])] for i, j in zip(left, best)]
    return dict(edge_count=len(nodes), path_rank=int(np.linalg.matrix_rank(P)),
                keyed_paths=[[n[:6] for n in reversed(path_to_root(i, parent))] for i in ids],
                path_candidates=per_path, alphabet_size=len(alphabet), off_path_post_hub=off_key_edges,
                joint_candidates=str(prod(per_path) * len(alphabet)**off_key_edges),
                paired_keyed_path_candidates_if_first_same_nonnull_source=same_source_count,
                cross_hub_first_step_matching=dict(best_pairs=first_matches, best_sum=float(best_score),
                                                 runner_up_sum=float(matches[1][0]), permutations=len(matches)),
                shared_cells=[[teachers[j // len(CAPS)], CAPS[j % len(CAPS)]] for j in shared])


def path_to_root(node, parent):
    path = [node]
    while node in parent:
        node = parent[node]
        path.append(node)
    return path


def planted():
    # r-u-v; r-w-x; r-y. First and second cap and teacher coordinates are anonymous to the Gram.
    edges = [(0, 1), (1, 2), (0, 3), (3, 4), (0, 5)]
    P = np.array([[1, 1, 0, 0, 0], [0, 0, 1, 1, 0]])
    alphabet = np.vstack([np.zeros(4, int), np.eye(4, dtype=int)])
    labels = np.array(list(product(range(5), repeat=5)))
    X = alphabet[labels]   # batch,edge,source; teacher-major
    truth = (1, 3, 2, 1, 4)
    ix = np.flatnonzero((labels == truth).all(axis=1)).item()
    src = np.arange(4)
    H = 0.18*np.eye(4) + 0.035*(src[:, None]//2 == src//2) + 0.075*(src[:, None]%2 == src%2)
    B = np.zeros((5, 6))
    for i, (p, c) in enumerate(edges):
        B[i, p], B[i, c] = -1, 1
    # Same starting vertex term, shared checkpoint rounding term, independent diffusion term.
    p = np.array([e[0] for e in edges]); nuisance = [p[:, None] == p, B @ B.T, np.eye(5)]
    tri = np.triu_indices(5)
    design = np.stack([v[tri] for v in nuisance], axis=1)
    perp = np.eye(len(tri[0])) - design @ np.linalg.pinv(design)
    raw = X @ H @ X.transpose(0, 2, 1)
    model = raw[:, tri[0], tri[1]] @ perp
    C = raw[ix] + sum(a * v for a, v in zip((0.04, 0.05, 0.54), nuisance))
    g = C[tri] @ perp
    gram_ok = np.linalg.norm(model - g, axis=1) < 1e-10
    paths_ok = np.all(P @ X == P @ X[ix], axis=-1)
    both_keys = paths_ok.all(axis=1)
    fibers = {'gram_only': int(gram_ok.sum()), 'keys_only': int(both_keys.sum()),
              'gram_plus_v': int((gram_ok & paths_ok[:, 0]).sum()),
              'gram_plus_x': int((gram_ok & paths_ok[:, 1]).sum()),
              'gram_plus_vx': int((gram_ok & both_keys).sum())}
    assert gram_ok[ix] and both_keys[ix] and fibers['gram_plus_vx'] == 1
    wrong = both_keys.copy(); wrong[ix] = False
    gap = np.linalg.norm(model[wrong] - g, axis=1).min()
    rng = np.random.default_rng(378)
    pool = np.flatnonzero(both_keys)
    trials = 80
    recovered = {}
    for d in (128, 1024, 8192):
        correct = 0
        for _ in range(trials):
            obs = rng.standard_normal((d, 5)) @ np.linalg.cholesky(C).T
            ghat = ((obs.T @ obs) / d)[tri] @ perp
            best = pool[np.linalg.norm(model[pool] - ghat, axis=1).argmin()]
            correct += int(best == ix)
        recovered[str(d)] = [correct, trials]
    return dict(alphabet='0=null, 1=aI, 2=aII, 3=bI, 4=bII', truth=list(truth), population_fibers=fibers,
                also_all_exact_fits_projected={k: list(map(int, row)) for k, row in enumerate(labels[gram_ok])},
                min_projected_l2_gap=float(gap), repeated_source_population_cos=float(C[0,3]/(C[0,0]*C[3,3])**.5),
                simulation_seed=378, exact_full_label_recoveries_by_dimension=recovered)


if __name__ == '__main__':
    teachers, keys, families = public_data()
    result = dict(public_families=families, g12=g12_counts(teachers, keys), planted=planted())
    print(json.dumps(result, indent=2))
