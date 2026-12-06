"""Aggregate the PlatoScale benchmark; no models, checkpoints or GPU needed.

python scale_stats.py --a AGENT_DIR --r RESULTS_DIR [--partial]
Only final raw/*.jsonl files count. --partial waits for BOTH controls and at
least one trained student; until then it exits successfully without writing.
scale_cells.csv has one row per included student/cap/teacher (both units).
JSON intervals are percentile 95% intervals; paired differences are mix minus
comparator (top-1 is a fraction, not percentage points).
"""
import argparse
import csv
import itertools
import json
import math
import os
import tempfile
from collections import defaultdict
from pathlib import Path

METHODS = ('raw', 'panel', 'p2s', 's2p', 'mix', 'shuffle_mix', 'uniform_mix', 'oracle')
NLL = ('student', *METHODS[1:-1])
COMPARATORS = ('panel', 'shuffle_mix', 'uniform_mix', 'oracle')
BASES = ('135', '360')
CONTROLS = tuple('ctrl' + b for b in BASES)
REPLICATES = 5000
BOOT_SEED = 42135


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f'duplicate JSON field: {key!r}')
        obj[key] = value
    return obj


def parse(text, where):
    def invalid(token):
        raise ValueError(f'non-finite JSON number {token}')
    try:
        obj = json.loads(text, object_pairs_hook=unique_fields, parse_constant=invalid)
        require(isinstance(obj, dict), 'expected a JSON object')
        return obj
    except ValueError as e:
        raise ValueError(f'{where}: {e}') from e


def rows(path):
    with path.open(encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            where = f'{path}:{n}'
            yield where, parse(line, where)


def response_key(r, where):
    key = tuple(r.get(k) for k in ('teacher', 'cap', 'id'))
    require(all(isinstance(s, str) and s for s in key), f'{where}: invalid (teacher, cap, id): {key}')
    return key


def load_examples(path):
    examples, by_id, by_index, train_prompts = {}, {}, {}, set()
    for where, r in rows(path):
        k = response_key(r, where)
        require(k not in examples, f'{where}: duplicate example {k}')
        i, prompt, answer = r.get('index'), r.get('prompt'), r.get('answer')
        require(type(i) is int and 0 <= i <= 59, f'{where}: invalid index')
        require(isinstance(prompt, str) and prompt and isinstance(answer, str), f'{where}: invalid text')
        identity = (k[1], i, prompt)
        require(by_id.setdefault(k[2], identity) == identity, f'{where}: inconsistent prompt ID {k[2]}')
        require(by_index.setdefault((k[1], i), k[2]) == k[2], f'{where}: inconsistent cap/index')
        examples[k] = i, prompt, len(answer.encode('utf-8'))
        if i < 40:
            train_prompts.add(prompt)
    # Canonical order for exact joins and deterministic floating-point means,
    # regardless of batching, length sorting or file order in the scorer.
    expected = {k: n for k, (i, p, n) in sorted(examples.items()) if i >= 40 and p not in train_prompts and n}
    caps = sorted({k[1] for k in examples}); teachers = sorted({k[0] for k in examples})
    cells = defaultdict(list)
    for i, (t, c, _) in enumerate(expected):
        cells[t, c].append(i)
    require(cells and set(cells) == set(itertools.product(teachers, caps)), 'missing entire held-out teacher/cap cell')
    return expected, caps, teachers, cells


def load_design(path):
    d = parse(path.read_text(encoding='utf-8'), path)
    keys, seeds, seen = {}, {}, set()
    for name, e in d.items():
        require(isinstance(e, dict), f'{name}: invalid design entry')
        b, k, r, s = (e.get(f) for f in ('base', 'key_id', 'repeat', 'seed'))
        require(b in BASES and all(type(x) is int for x in (k, r, s)) and k >= 0 and r >= 0,
                f'{name}: invalid design coordinates')
        require(name == f'b{b}_k{k}_r{r}', f'{name}: name disagrees with base/key/repeat')
        src = e.get('sources')
        require(isinstance(src, list) and src and all(isinstance(p, list) and len(p) == 2 and
                all(isinstance(v, str) and v for v in p) for p in src), f'{name}: invalid (teacher,cap) sources')
        require(len({c for _, c in src}) == len(src), f'{name}: multiple positives for same capability')
        pairs = frozenset(map(tuple, src))
        require(keys.setdefault(k, pairs) == pairs, f'{name}: different sources for same key_id')
        require(seeds.setdefault(r, s) == s, f'{name}: inconsistent seed for repeat')
        e['sources'] = pairs
        seen.add((b, k, r))
    require(d and seen == set(itertools.product(BASES, keys, seeds)), 'design missing base/key/repeat combination')
    require(len(set(seeds.values())) == len(seeds), 'distinct repeats have identical seeds')
    require(len(set(keys.values())) == len(keys), 'same source design assigned multiple key IDs')
    return d


def read_raw(path, expected, index):
    import numpy as np
    fields = {'id', 'cap', 'teacher', 'ntok', 'nbytes', *NLL}
    sums = np.empty((len(index), len(NLL))); tokens = np.zeros(len(index), dtype=np.int64)
    for where, r in rows(path):
        require(r.keys() == fields, f'{where}: missing/extra columns {fields ^ r.keys()}')
        k = response_key(r, where)
        require(k in index, f'{where}: unexpected response {k}')
        i = index[k]
        require(not tokens[i], f'{where}: duplicate response {k}')
        require(type(r['ntok']) is int and 0 < r['ntok'] <= np.iinfo(np.int64).max, f'{where}: invalid ntok')
        require(type(r['nbytes']) is int and r['nbytes'] == expected[k], f'{where}: incorrect UTF-8 length for {k}')
        for f in NLL:
            x = r[f]
            require(type(x) in (int, float) and math.isfinite(x) and x >= 0, f'{where}: invalid {f} NLL for {k}')
        tokens[i] = r['ntok']; sums[i] = [r[f] for f in NLL]
    if not tokens.all():
        missing = [k for k, i in index.items() if not tokens[i]]
        raise ValueError(f'{path}: missing {len(missing)} responses, e.g. {missing[:3]}')
    return sums, tokens


def make_cells(raw, names, meta, expected, caps, teachers, cells):
    import numpy as np
    index = {k: i for i, k in enumerate(expected)}
    byte_count = np.array(list(expected.values()))
    # Controls must appear first. Their native losses (never their panel
    # losses) supply the matched-base oracle, including for the controls.
    oracles = {}; tokens = None; csv_rows = []
    shape = (len(names), len(caps), len(teachers))
    y = np.zeros(shape, dtype=bool)
    scores = np.empty((2, len(METHODS), *shape))
    for s, name in enumerate(names):
        e = meta[name]; base = e['base']
        loss, ntok = read_raw(raw / (name + '.jsonl'), expected, index)
        if tokens is None:
            tokens = ntok
        require(np.array_equal(tokens, ntok), f'{name}: per-response ntok differs with shared tokenizer')
        student = loss[:, 0]
        if name in CONTROLS:
            oracles[base] = student.copy()
        diff = np.column_stack((student, student[:, None] - loss[:, 1:], student - oracles[base]))
        normed = (diff / ntok[:, None], diff / byte_count[:, None])
        for c, cap in enumerate(caps):
            for t, teacher in enumerate(teachers):
                rows_ix = cells[teacher, cap]; pos = (teacher, cap) in e['sources']
                y[s, c, t] = pos
                row = dict(student=name, base=base, seed=e['seed'], key_id=e['key_id'], repeat=e['repeat'],
                           control=int(name in CONTROLS), cap=cap, teacher=teacher, positive=int(pos),
                           n=len(rows_ix), ntok=int(ntok[rows_ix].sum()), nbytes=int(byte_count[rows_ix].sum()))
                for unit, values in enumerate(normed):
                    means = values[rows_ix].mean(axis=0)
                    scores[unit, :, s, c, t] = means
                    row.update({m + ('_bytes' if unit else ''): float(v) for m, v in zip(METHODS, means)})
                csv_rows.append(row)
    require(np.isfinite(scores).all(), 'nonfinite cell mean')
    require(y.sum() == sum(len(meta[n]['sources']) for n in names), 'label count differs from design')
    return scores, y, csv_rows


class MetricCounts:
    """Sufficient statistics for arbitrary whole-student multiplicities."""
    def __init__(self, scores, y):
        import numpy as np
        m, s, c, t = scores.shape
        self.positives = y.sum(axis=(1, 2)); self.negatives = c*t - self.positives
        winners = scores == scores.min(axis=-1, keepdims=True)
        count = winners.sum(axis=-1)
        self.trained_caps = y.any(axis=-1)
        self.top_ties = (count > 1) & self.trained_caps
        self.credit = (winners & y).sum(axis=-1) / count  # zero on untrained caps
        self.credit_sum = self.credit.sum(axis=-1)
        # [method, positive student, negative student]: distinct-cell pair
        # counts with equal scores getting half credit. Bootstrap the pooled
        # AUROC, NOT a mean of per-student AUROCs (controls have no positives).
        self.u = np.zeros((m, s, s)); self.ties = np.zeros((m, s, s), dtype=np.int64)
        v = scores.reshape(m, s, c*t); labels = y.reshape(s, c*t)
        for i in range(s):
            for q in np.flatnonzero(labels[i]):
                pos = v[:, i, q, None, None]
                self.u[:, i, :] += ((pos < v) & ~labels).sum(axis=-1)
                self.ties[:, i, :] += ((pos == v) & ~labels).sum(axis=-1)
        self.u += .5 * self.ties


def bootstrap_weights(entries):
    """Each draw is reused for all caps, classes, methods and their contrasts."""
    import numpy as np
    rng = np.random.default_rng(BOOT_SEED)
    n = len(entries)
    independent = np.ones((REPLICATES, n)); clustered = independent.copy()
    trained = [i for i, e in enumerate(entries) if e['key_id'] is not None]
    for base in BASES:
        ix = [i for i in trained if entries[i]['base'] == base]
        if ix:
            independent[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1/len(ix)), REPLICATES)
    keys = sorted({entries[i]['key_id'] for i in trained})
    w = rng.multinomial(len(keys), np.full(len(keys), 1/len(keys)), REPLICATES)
    for i in trained:
        clustered[:, i] = w[:, keys.index(entries[i]['key_id'])]
    return {'student_stratified': independent, 'repeated_key': clustered}


def binary_comparison(a, b):
    # A tied minimum which includes the true teacher earns fractional credit.
    # McNemar is binary: do not round fractions or choose winners by input order.
    binary = ((a == 0) | (a == 1)) & ((b == 0) | (b == 1))
    wins = int(((a > b) & binary).sum()); losses = int(((a < b) & binary).sum())
    n = wins + losses
    p = min(1., 2 * sum(math.comb(n, j) for j in range(min(wins, losses)+1)) / (2**n))
    return dict(mix_only=wins, comparator_only=losses, both_correct=int(((a == 1) & (b == 1)).sum()),
                both_wrong=int(((a == 0) & (b == 0)).sum()), excluded_fractional=int((~binary).sum()),
                discordant=n, p_two_sided_exact=p)


def summarize(counts, ix, names, meta):
    import numpy as np
    entries = [meta[names[i]] for i in ix]
    pos = counts.positives[ix]; neg = counts.negatives[ix]
    p, n = int(pos.sum()), int(neg.sum()); require(p and n, 'undefined AUROC: empty class')
    u = counts.u[:, ix][:, :, ix]; credit = counts.credit_sum[:, ix]
    methods = {}; paired = {}; mix = METHODS.index('mix')
    point = np.column_stack((u.sum(axis=(1, 2))/(p*n), credit.sum(axis=1)/p))
    ties = counts.ties[:, ix][:, :, ix].sum(axis=(1, 2))
    trained_caps = counts.trained_caps[ix]; require(trained_caps.sum() == p, 'not one positive per trained cap')
    def metrics(v):
        return dict(auroc=v[0].tolist(), top1=v[1].tolist())
    for j, m in enumerate(METHODS):
        methods[m] = dict(**metrics(point[j]), top1_correct_credit=float(credit[j].sum()),
                          tied_positive_negative_pairs=int(ties[j]),
                          tied_top1_decisions=int(counts.top_ties[j, ix].sum()), ci95={})
        if m in COMPARATORS:
            # Boolean indexing preserves identical student and capability order.
            paired[m] = dict(**metrics(point[mix] - point[j]), ci95={}, mcnemar=binary_comparison(
                counts.credit[mix, ix][trained_caps], counts.credit[j, ix][trained_caps]))
    for scheme, w in bootstrap_weights(entries).items():
        # Repeated key clusters can be unbalanced in a partial snapshot. Always
        # recompute both denominators from that draw's actual cluster weights.
        wp = w @ pos; wn = w @ neg
        require((wp > 0).all() and (wn > 0).all(), 'empty bootstrap class')
        auc = np.column_stack([((w @ kernel) * w).sum(axis=1)/(wp*wn) for kernel in u])
        draws = np.stack((auc, (w @ credit.T)/wp[:, None]), axis=-1)
        require(np.isfinite(draws).all(), 'nonfinite bootstrap statistic')
        intervals = np.quantile(draws, [.025, .975], axis=0)
        for j, m in enumerate(METHODS):
            methods[m]['ci95'][scheme] = metrics(intervals[:, j].T)
            if m in paired:
                delta = draws[:, mix] - draws[:, j]
                paired[m]['ci95'][scheme] = metrics(np.quantile(delta, [.025, .975], axis=0).T)
    trained = [e for e in entries if e['key_id'] is not None]
    return dict(students=[names[i] for i in ix], n_trained=len(trained), n_controls=len(ix)-len(trained),
                n_distinct_keys=len({e['key_id'] for e in trained}), positive=p, negative=n,
                positive_negative_pairs=p*n, top1_decisions=p, methods=methods, mix_minus=paired)


def breakouts(names, meta):
    yield 'pooled', 'all', list(range(len(names)))
    trained = [n for n in names if n not in CONTROLS]
    seeds = sorted({meta[n]['seed'] for n in trained})
    for base in BASES:
        if any(meta[n]['base'] == base for n in trained):
            yield 'by_base', base, [i for i, n in enumerate(names) if meta[n]['base'] == base]
    for seed in seeds:
        ix = [i for i, n in enumerate(names) if n in CONTROLS or meta[n]['seed'] == seed]
        yield 'by_seed', str(seed), ix
        for base in BASES:
            sub = [i for i in ix if meta[names[i]]['base'] == base]
            if any(names[i] not in CONTROLS for i in sub):
                yield 'by_base_seed', f'{base}:{seed}', sub


def publish(results, partial, report, cells):
    dest = results / ('partial_metrics.json' if partial else 'scale_metrics.json')
    # Serialize both before replacing either. Publish metrics last.
    text = json.dumps(report, indent=2, allow_nan=False) + '\n'
    with tempfile.TemporaryDirectory(dir=results) as staging:
        stage = Path(staging)
        (stage / dest.name).write_text(text, encoding='utf-8')
        table = stage / 'scale_cells.csv'
        with table.open('w', encoding='utf-8', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=list(cells[0])); writer.writeheader(); writer.writerows(cells)
        table.replace(results / table.name)
        (stage / dest.name).replace(dest)
    print(f'Wrote {dest} and {results / table.name} ({len(cells)} cells)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--a', required=True, type=Path, metavar='AGENT_DIR')
    parser.add_argument('--r', required=True, type=Path, metavar='RESULTS_DIR')
    parser.add_argument('--partial', action='store_true'); a = parser.parse_args()
    raw = a.r / 'raw'; found = {p.stem for p in raw.glob('*.jsonl')}
    if a.partial and not found:
        print('Pending: no completed raw/*.jsonl; no outputs written.'); return
    design = load_design(a.a / 'design.json'); planned = set(design) | set(CONTROLS)
    require(not found - planned, f'unexpected raw targets: {sorted(found - planned)}')
    missing = sorted(planned - found)
    require(a.partial or not missing, f'missing final raw files for: {missing}')
    trained = sorted(found & design.keys())
    if not trained or not set(CONTROLS) <= found:
        print(f'Pending: need both controls and at least one trained student. Missing: {missing}. No outputs written.'); return
    names = [*CONTROLS, *trained]; meta = dict(design)
    for base, name in zip(BASES, CONTROLS):
        meta[name] = dict(base=base, key_id=None, seed=None, repeat=None, sources=frozenset())
    expected, caps, teachers, cells = load_examples(a.a / 'examples.jsonl')
    for name, e in design.items():
        require(e['sources'] <= cells.keys(), f'{name}: unknown teacher/cap in design: {e["sources"] - cells.keys()}')
    scores, y, csv_rows = make_cells(raw, names, meta, expected, caps, teachers, cells)
    report = dict(partial=a.partial, complete=not missing, missing=missing, included=names,
                  n_planned_trained=len(design), eval_responses=len(expected), caps=caps, teachers=teachers,
                  score='Mean per-answer (native student NLL sum - reference NLL sum)/student answer tokens; common_bytes changes only denominator to answer UTF-8 length. Raw reference is zero. Oracle uses same-base control native NLL. No between-student normalization.',
                  decisions='Lower is better. AUROC pools all cells (ties half credit); top1 uses trained caps only (uniform credit among exact minimum ties).',
                  controls='Both fixed in pooled and seed analyses, respective control fixed in base and base:seed analyses.',
                  intervals=dict(level=.95, type='paired percentile', replicates=REPLICATES, rng_seed=BOOT_SEED,
                      student_stratified='Resample trained students within each base with replacement; retain all cells and caps together.',
                      repeated_key='Resample key_id with replacement; retain all its sizes, seeds, caps and cells together. Conditional on observed key members for partial results.'),
                  mcnemar_note='Exact two-sided binomial test on discordant binary paired decisions; excludes fractional credits. Decisions within student/key are dependent; use cluster intervals for uncertainty.')
    for j, unit in enumerate(('primary', 'common_bytes')):
        counts = MetricCounts(scores[j], y); section = {}
        for group, label, ix in breakouts(names, meta):
            stats = summarize(counts, ix, names, meta)
            if group == 'pooled':
                section[group] = stats
            else:
                section.setdefault(group, {})[label] = stats
        report[unit] = section
    publish(a.r, a.partial, report, csv_rows)


if __name__ == '__main__':
    # This is a small aggregation alongside training jobs, not a BLAS workload
    # that should consume a node's default multithreaded pool.
    for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[var] = '1'
    main()
