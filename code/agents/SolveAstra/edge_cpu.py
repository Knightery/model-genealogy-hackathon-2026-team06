"""Single-student, chosen-token singleton-nucleus diagnostic. Run from any cwd."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

P = Path(__file__).resolve().parents[2]
F = P / 'results/FwdGain'
CAPS = ('reasoning', 'math', 'IF', 'agentic')
CUTS = (.90, .80)  # putative cutoff, sham cutoff; no scanning
WIDTH = .04


def records(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        for line in f:
            yield json.loads(line)


def selected(path, ids):
    return {r['text_id']: r for r in records(path) if r['variant'] == 'c' and r['text_id'] in ids}


def visible_pieces(tok):
    special = {k for k, t in tok.get_added_tokens_decoder().items() if t.special}

    @lru_cache(None)
    def piece(i):
        return '' if i in special else tok.decode([i], skip_special_tokens=False)

    def spans(ids, text):
        pieces = [piece(i) for i in ids]
        # Don't guess offsets after a normalization, byte fallback, truncated UTF-8,
        # or role marker. Prefix comparison works for the 512-token cut too.
        if (not all(pieces) or any('\ufffd' in s for s in pieces)
                or not text.startswith(''.join(pieces))):
            return None
        pos = 0
        out = {}
        for j, s in enumerate(pieces):
            out[pos, pos + len(s)] = j
            pos += len(s)
        return out
    return spans


def estimate(m):
    # Columns: n, sum x, sum x*x, sum y, sum x*y. Separate linear fits on each side.
    n, x, xx, y, xy = np.moveaxis(m, -1, 0)
    d = n * xx - x * x
    return np.divide(xx * y - x * xy, d, out=np.full_like(d, np.nan), where=d > 1e-12)


def summarize(clusters):
    if not clusters:
        return {'sites': [0, 0], 'prompts': 0}
    m = np.array(list(clusters.values()))
    total = m.sum(axis=0)
    def jump(a):
        lines = estimate(a)
        return lines[..., 1] - lines[..., 0]
    value = jump(total)
    # Paired-cluster bootstrap, both sides of an edge travel with the prompt.
    seed = np.random.default_rng(1729)
    draws = jump(m[seed.integers(0, len(m), (1999, len(m)))].sum(axis=1))
    draws = draws[np.isfinite(draws)]
    each = jump(m)
    return dict(sites=total[:, 0].astype(int).tolist(), prompts=len(m),
                prompt_positive=int(np.sum(each > 0)), prompt_estimable=int(np.isfinite(each).sum()),
                jump=float(value), ci95=np.quantile(draws, [.025, .975]).tolist(),
                ci_one_sided_9875_lower=float(np.quantile(draws, .0125)), draws=int(len(draws)))


def run(sid):
    meta = json.loads((F / f'lp_{sid}.meta.json').read_text())
    tag = {'gemma': '1332fa', 'harmony': '9e85d3'}[meta['family']]
    raw = {r['text_id']: r for r in records(P / 'results/GLMPOC/corpus_raw.jsonl')
           if r['kind'] == 'teacher' and r['source'] != 'maverick' and r['content'].strip()}
    student = selected(F / f'lp_{sid}.jsonl.gz', raw)
    teacher = selected(P / 'results/TeacherWB/maverick.jsonl.gz', raw)
    side = selected(F / f'spans_{tag}.jsonl.gz', raw)  # tokenizer layout only; no model scores
    assert student.keys() == teacher.keys() == side.keys() == raw.keys()
    t = Tokenizer.from_file(str(next((P / 'agents/TeacherMav/tokenizers/maverick').glob('*/tokenizer.json'))))
    s = Tokenizer.from_file(str(F / 'tok' / tag / 'tokenizer.json'))
    ts, ss = visible_pieces(t), visible_pieces(s)
    clusters = defaultdict(lambda: defaultdict(lambda: np.zeros((2, 5))))
    seen = defaultdict(set)
    qc = Counter()
    for k, r in sorted(raw.items()):
        y = r['content']; sr = side[k]; ls = student[k]['tok_lp']; lt = teacher[k]['tok_lp']
        ti = t.encode(y, add_special_tokens=False).ids[:512]
        assert len(ti) == len(lt) and len(sr['target_ids']) == len(ls)
        assert all(sr[x] == student[k][x] for x in ('n_prefix', 'n_a', 'n_b'))
        if sr['straddle'] or y != y.strip():
            qc['straddle_or_trim'] += 1
            continue
        a, b = ts(ti, y), ss(sr['target_ids'], y)
        if a is None or b is None:
            qc['nonliteral_piece_path'] += 1
            continue
        qc['rows_used'] += 1
        cap, prompt = r['cap'], r['prompt_id']
        for span in a.keys() & b.keys():
            i, j = a[span], b[span]
            if not (8 <= i < 256 and 8 <= j < 256) or not y[slice(*span)].isascii():
                continue
            p = math.exp(lt[i])
            for q in CUTS:
                x = p - q
                if abs(x) >= WIDTH:
                    continue
                identity = (y[:span[1]], span[0])
                if identity in seen[q, prompt]:
                    continue
                seen[q, prompt].add(identity)
                v = math.exp(ls[j]); mat = clusters[q, cap][prompt]
                mat[int(x >= 0)] += [1., x, x*x, v, x*v]
    report = {str(q): {c: summarize(clusters[q, c]) for c in CAPS} for q in CUTS}
    return dict(student=sid, qc=dict(qc), proposed_q=CUTS[0], sham_q=CUTS[1], width=WIDTH, by_cut=report)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('student', choices=['378bfb', '1332fa', '5ea7dc'])
    print(json.dumps(run(ap.parse_args().student), indent=2, allow_nan=False))
