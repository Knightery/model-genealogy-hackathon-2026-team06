"""Gate 2: python stats_mid.py [--out DIR] (default: $SWAP_OUT).

CPU only. Requires completed scores_<id>.jsonl files and design.json. If
indices 40..59 were filtered, data_manifest.json must name the retained panel.
Writes stats_mid.json, stats_mid.txt, cells_mid.csv and decisions_mid.csv.
"""
import argparse
import csv
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np


CAPS = ('IF', 'agentic', 'math', 'reasoning')
TEACHERS = ('beam', 'ergo', 'inkling', 'large', 'large3', 'maverick', 'muse', 'nemotron')
EXCLUDE = {'maverick', 'large3'}
RECIPES, SEEDS = 9, 3
TRAINED = tuple(f'r{r}s{s}' for r in range(RECIPES) for s in range(SEEDS))
STUDENTS = (*TRAINED, 'untouched')
LABELS = {
    'none': 'Student alone (zero reference loss)', 'direct': 'A directly',
    'fact_a_to_s': 'Fact fit: A lower → student upper', 'fact_s_to_a': 'Fact fit: student lower → A upper',
    'resp_a_to_s': 'Response fit: A lower → student upper', 'resp_s_to_a': 'Response fit: student lower → A upper',
    'mix_fact': 'Direct + both fact grafts', 'mix_resp': 'Direct + both response grafts',
    'mix_fact_shuf': 'Direct + shuffled fact grafts', 'mix_resp_shuf': 'Direct + shuffled response grafts',
    'uniform': 'Direct + uniform smoothing (1:2)', 'oracle': 'True base B (oracle only)',
}
METHODS = tuple(LABELS)
FITTED = ('fact_a_to_s', 'fact_s_to_a', 'resp_a_to_s', 'resp_s_to_a', 'mix_fact', 'mix_resp')
COMPARATORS = ('direct', 'uniform')
BOOT_SEED, REPLICATES = 24713, 10000


def require(test, message):
    if not test:
        raise ValueError(message)


def load_object(text, where):
    def unique(pairs):
        obj = {}
        for k, v in pairs:
            require(k not in obj, f'duplicate field {k}')
            obj[k] = v
        return obj
    try:
        obj = json.loads(text, object_pairs_hook=unique)
        require(isinstance(obj, dict), 'expected an object')
        return obj
    except ValueError as exc:
        raise ValueError(f'{where}: {exc}') from exc


def metadata(root):
    path = root / 'design.json'
    design = load_object(path.read_text(), path)
    require(set(design) == set(STUDENTS) and design['untouched'] == {}, f'{path}: expected 27 trained IDs and untouched: {{}}')
    for i, sid in enumerate(TRAINED):
        d = design[sid]
        require(isinstance(d, dict) and set(d) == set(CAPS) and set(d.values()) <= set(TEACHERS), f'{sid}: invalid sources')
        require(d == design[TRAINED[i - i % SEEDS]], f'{sid}: seeds within a recipe disagree')
    path = root / 'data_manifest.json'
    indices = (load_object(path.read_text(), path)['indices']['test'] if path.exists()
               else {c: list(range(40, 60)) for c in CAPS})
    require(set(indices) == set(CAPS), 'invalid test manifest capabilities')
    for c, idx in indices.items():
        require(isinstance(idx, list) and idx and all(type(i) is int and 40 <= i < 60 for i in idx)
                and len(set(idx)) == len(idx), f'{c}: invalid test indices')
    return design, {c: sorted(indices[c]) for c in CAPS}


def read_cells(root, design, indices):
    """Pair on exact example identity and token counts before micro-averaging."""
    keys = {(c, t, i) for c in CAPS for t in TEACHERS for i in indices[c]}
    expected_files = {f'scores_{s}.jsonl' for s in STUDENTS}
    found = {p.name for p in root.glob('scores_*.jsonl')}
    require(found == expected_files, f'score files missing={sorted(expected_files-found)}, unexpected={sorted(found-expected_files)}')
    tokens = {}
    y = np.zeros((len(STUDENTS), len(CAPS), len(TEACHERS)), dtype=bool)
    scores = np.empty((len(METHODS), *y.shape))
    cells = []
    for s, sid in enumerate(STUDENTS):
        path = root / f'scores_{sid}.jsonl'
        examples = {}
        with path.open() as f:
            for line_no, line in enumerate(f, 1):
                where = f'{path}:{line_no}'
                row = load_object(line, where)
                c, t, i = key = row['cap'], row['teacher'], row['idx']
                require(row['student'] == sid and type(i) is int and key in keys and key not in examples,
                        f'{where}: wrong student, unexpected or duplicate test example {key}')
                n = row['n']
                require(type(n) is int and n > 0 and tokens.setdefault(key, n) == n, f'{where}: invalid or inconsistent token count')
                refs = row['ref_nll']
                require(isinstance(refs, dict), f'{where}: ref_nll must be an object')
                refs.setdefault('none', 0)
                require(refs.keys() == LABELS.keys() and refs['none'] == 0, f'{where}: wrong reference keys or nonzero none')
                losses = [row['student_nll'], *(refs[m] for m in METHODS)]
                require(all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in losses), f'{where}: invalid NLL sum')
                examples[key] = losses
        require(examples.keys() == keys, f'{path}: missing {len(keys-examples.keys())} examples: {sorted(keys-examples.keys())[:5]}')
        for j, c in enumerate(CAPS):
            truth = design[sid].get(c)
            for k, t in enumerate(TEACHERS):
                ids = [(c, t, i) for i in indices[c]]
                n = sum(tokens[key] for key in ids)
                sums = [math.fsum(column) for column in zip(*(examples[key] for key in ids))]
                y[s, j, k] = truth == t
                cell = dict(student=sid, recipe=s // SEEDS if sid != 'untouched' else None,
                            cap=c, teacher=t, true_teacher=truth, positive=int(t == truth),
                            keep_in_six_auc=int(t not in EXCLUDE),
                            six_top1_candidate=int(t not in EXCLUDE and truth is not None and truth not in EXCLUDE),
                            examples=len(ids), tokens=n, student_nll_sum=sums[0])
                for h, (method, ref) in enumerate(zip(METHODS, sums[1:])):
                    score = (sums[0] - ref) / n
                    cell[f'{method}_ref_sum'] = ref
                    cell[f'{method}_score'] = scores[h, s, j, k] = score
                cells.append(cell)
    return scores, y, cells


def pair_counts(scores, labels):
    """Concordant (lower positive loss) and tied pairs, by ordered recipe pair.

    The final group is untouched. Its negatives enter the descriptive pooled
    estimate only, not the trained-only contrasts or bootstrap population.
    """
    groups = [slice(i, i + SEEDS) for i in range(0, len(TRAINED), SEEDS)] + [slice(len(TRAINED), None)]
    pos = [scores[g][labels[g]] for g in groups]
    neg = [np.sort(scores[g][~labels[g]]) for g in groups]
    wins = np.empty((len(groups), len(groups)), dtype=np.int64)
    ties = np.empty_like(wins)
    for j, b in enumerate(neg):
        for i, a in enumerate(pos):
            lo = np.searchsorted(b, a, side='left')
            hi = np.searchsorted(b, a, side='right')
            wins[i, j] = (b.size - hi).sum()
            ties[i, j] = (hi - lo).sum()
    return wins, ties


def auc_summary(wins, ties, p, n):
    w, t = int(wins.sum()), int(ties.sum())
    return dict(positive=p, negative=n, concordant=w, tied=t, pairs=p*n, auroc=(w + .5*t)/(p*n))


def panel(name, teachers, scores, y, design, weights):
    ix = [TEACHERS.index(t) for t in teachers]
    scores, y = scores[..., ix], y[..., ix]
    # All retained cells are labelled against the original design. A cap with
    # an excluded source has no positive; its other six cells ARE negatives.
    eligible = y.any(axis=-1)
    winners = scores.argmin(axis=-1)  # candidate order is lexical, including after restriction
    tied = (scores == scores.min(axis=-1, keepdims=True)).sum(axis=-1)
    correct = np.take_along_axis(np.broadcast_to(y, scores.shape), winners[..., None], axis=-1)[..., 0]
    den = int(eligible.sum())
    p_recipe = y[:-1].reshape(RECIPES, -1).sum(axis=1)
    n_recipe = (~y[:-1]).reshape(RECIPES, -1).sum(axis=1)
    p, n, n0 = int(p_recipe.sum()), int(n_recipe.sum()), int(y[-1].size)
    require(p == den and p > 0 and n > 0 and not eligible[-1].any(), 'invalid labels for pooled discrimination')
    wp, wn = weights @ p_recipe, weights @ n_recipe
    valid = (wp > 0) & (wn > 0)
    w, wp, wn = weights[valid], wp[valid], wn[valid]
    require(len(w) > 0, 'no bootstrap draws contain both classes')
    methods, decisions = {}, []
    point = np.empty((len(METHODS), 2))
    draws = np.empty((len(w), len(METHODS), 2))
    for m, method in enumerate(METHODS):
        for s, sid in enumerate(STUDENTS):
            for c, cap in enumerate(CAPS):
                ok = eligible[s, c]
                decisions.append(dict(panel=name, method=method, student=sid, cap=cap, true_teacher=design[sid].get(cap),
                    status='eligible' if ok else ('untouched' if sid == 'untouched' else 'true_teacher_excluded'),
                    prediction=teachers[winners[m, s, c]] if ok else None, n_minima=int(tied[m, s, c]) if ok else None,
                    correct=int(correct[m, s, c]) if ok else None))
        wins, ties = pair_counts(scores[m], y)
        both = auc_summary(wins, ties, p, n+n0)
        u, t = wins[:-1, :-1], ties[:-1, :-1]
        trained = auc_summary(u, t, p, n)
        k_recipe = correct[m, :-1].reshape(RECIPES, -1).sum(axis=1)
        k = int(k_recipe.sum())
        ctrl = scores[m, -1]
        methods[method] = dict(top1_k=k, top1_n=den, top1=k/den, tied_top1=int(((tied[m] > 1) & eligible).sum()),
            trained=trained, with_untouched=both, untouched=dict(cells=n0, positive=0, top1=None, auroc=None,
                score_lt_zero=int((ctrl < 0).sum()), score_eq_zero=int((ctrl == 0).sum()),
                mean=float(ctrl.mean()), min=float(ctrl.min()), max=float(ctrl.max())))
        point[m] = [k / den, trained['auroc']]
        draws[:, m, 0] = (w @ k_recipe) / wp
        # Every replicate recomputes the pooled U statistic. Replicating a
        # recipe replicates both its positive cells and its negative cells.
        draws[:, m, 1] = ((w @ (2*u + t)) * w).sum(axis=1) / (2*wp*wn)

    winner = max(FITTED, key=lambda m: tuple(point[METHODS.index(m)]))
    pairs = [(a, b) for a in FITTED for b in COMPARATORS]
    ia, ib = ([METHODS.index(pair[i]) for pair in pairs] for i in range(2))
    diff = point[ia] - point[ib]
    delta = draws[:, ia] - draws[:, ib]
    percentiles = np.quantile(delta, [.025, .975], axis=0)
    # For each endpoint take the largest centered error over ALL possible
    # selected comparisons. Bonferroni across the two endpoint families.
    radius = np.quantile(np.abs(delta - diff).max(axis=1), .975, axis=0, method='higher')
    contrasts = {m: {} for m in FITTED}
    for i, (a, b) in enumerate(pairs):
        ac, bc = correct[ia[i]][eligible], correct[ib[i]][eligible]
        entry = dict(a_only=int((ac & ~bc).sum()), baseline_only=int((~ac & bc).sum()),
                     both_correct=int((ac & bc).sum()), both_wrong=int((~ac & ~bc).sum()), n=den)
        for j, label in enumerate(('top1', 'auroc')):
            d = float(diff[i, j])
            entry[label] = dict(delta=d, paired95=percentiles[:, i, j].tolist(),
                                simultaneous95=[max(-1., d-radius[j]), min(1., d+radius[j])])
        contrasts[a][b] = entry
    result = dict(teachers=teachers, methods=methods, winner=winner, contrasts=contrasts, top1_decisions=den,
                  trained_caps_with_excluded_source=len(TRAINED)*len(CAPS)-den,
                  bootstrap_valid=len(w), bootstrap_undefined=int((~valid).sum()))
    return result, decisions


NOTES = (
    'Each score is (sum student NLL − sum reference NLL) / sum response tokens within student × capability × teacher. '
    'Lowest score wins; exact top-1 ties use lexical teacher ID (tie counts in JSON and CSV).',
    'Top-1 requires a retained true source. AUROC compares every retained positive to every retained negative, '
    'half credit for ties. If a true source was excluded, its remaining candidate cells are all negative. '
    'The six-teacher sensitivity restricts candidates, not the training histories.',
    'Primary AUROC and contrasts use trained students only. The pooled companion adds the single untouched student’s '
    'negatives once. Untouched alone has neither a naming decision nor a defined AUROC; negative score is not a presence test.',
    'Select by trained-only top-1, then trained-only pooled AUROC, then listed fitted method order. '
    'Controls, shuffled fits and the oracle cannot win. The fact probability mixture is prespecified separately.',
    'Intervals resample nine whole recipes with replacement, retaining all seeds, labels, capabilities and methods together. '
    'Paired95 is the percentile interval for a fixed contrast; it does not account for picking the winner. '
    'Simultaneous95 uses the 97.5% bootstrap quantile of the largest absolute centered contrast error per endpoint '
    'over six fitted rows × two baselines (Bonferroni across two endpoints). Bands are per panel, not across panels. '
    'Only nine clusters; uncertainty is approximate and conditional on these evaluation texts and model pair.',
)


def render(report):
    lines = ['Gate 2 — held-out teacher naming', *NOTES]
    primary_winner = report['panels']['all_eight']['winner']
    for name, r in report['panels'].items():
        n = r['top1_decisions']
        counts = r['methods']['none']['trained']
        lines += ['', f'{name}: {n} trained decisions; {r["trained_caps_with_excluded_source"]} trained capabilities skipped for top-1.',
                  f'Trained AUROC: {counts["positive"]} positive / {counts["negative"]} negative cells. '
                  f'Chance: top-1 1/{len(r["teachers"])}, AUROC 0.5.',
                  '| Reference | Top-1 k/n | AUROC trained | AUROC + untouched | Untouched score < 0 |',
                  '|---|---:|---:|---:|---:|']
        for method, m in r['methods'].items():
            ctrl = m['untouched']
            lines.append(f'| {LABELS[method]} | {m["top1_k"]}/{n} | {m["trained"]["auroc"]:.5f} | '
                         f'{m["with_untouched"]["auroc"]:.5f} | {ctrl["score_lt_zero"]}/{ctrl["cells"]} |')
        lines += [f'Best fitted row on this panel: {LABELS[r["winner"]]}. '
                  f'Prespecified: {LABELS["mix_fact"]}. Full-panel winner: {LABELS[primary_winner]}.',
                  'Trained-only differences (first row minus baseline; top-1 in percentage points, AUROC in units).',
                  '| Fitted row | Baseline | Wins/losses of n decisions | Endpoint | Difference | Paired 95% | Simultaneous 95% |',
                  '|---|---|---:|---|---:|---:|---:|']
        for a in dict.fromkeys((r['winner'], 'mix_fact', primary_winner)):
            for b, v in r['contrasts'][a].items():
                for ep, factor in [('top1', 100), ('auroc', 1)]:
                    info = v[ep]
                    def ci(key):
                        lo, hi = info[key]
                        return f'[{lo*factor:+.4f}, {hi*factor:+.4f}]'
                    lines.append(f'| {LABELS[a]} | {LABELS[b]} | {v["a_only"]}/{v["baseline_only"]} of {n} | {ep} | '
                                 f'{factor*info["delta"]:+.4f} | {ci("paired95")} | {ci("simultaneous95")} |')
    return '\n'.join(lines) + '\n'


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=Path(os.getenv('SWAP_OUT', '/home/team06/wg/results/PlatoMid')))
    root = cli.parse_args().out
    design, indices = metadata(root)
    scores, y, cells = read_cells(root, design, indices)
    weights = np.random.default_rng(BOOT_SEED).multinomial(RECIPES, np.full(RECIPES, 1/RECIPES), REPLICATES)
    report = dict(notes=NOTES, label_key=LABELS, fitted_order=FITTED, prespecified='mix_fact', primary_panel='all_eight',
                  recipes=RECIPES, seeds_per_recipe=SEEDS, bootstrap_replicates=REPLICATES, bootstrap_seed=BOOT_SEED,
                  indices=indices, student_count=len(STUDENTS), scored_examples=sum(x['examples'] for x in cells),
                  scored_tokens=sum(x['tokens'] for x in cells), cell_count=len(cells), panels={})
    decisions = []
    for name, teachers in [('all_eight', TEACHERS), ('without_maverick_large3', tuple(t for t in TEACHERS if t not in EXCLUDE))]:
        report['panels'][name], rows = panel(name, teachers, scores, y, design, weights)
        decisions.extend(rows)
    text = render(report)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        for filename, rows in [('cells_mid.csv', cells), ('decisions_mid.csv', decisions)]:
            with (stage / filename).open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        (stage / 'stats_mid.txt').write_text(text, encoding='utf-8')
        (stage / 'stats_mid.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        for filename in ('cells_mid.csv', 'decisions_mid.csv', 'stats_mid.txt', 'stats_mid.json'):
            (stage / filename).replace(root / filename)
    print(text, end='')


if __name__ == '__main__':
    main()
