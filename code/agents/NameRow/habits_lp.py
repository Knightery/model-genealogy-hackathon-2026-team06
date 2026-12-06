"""Likelihood where it matters: one student's log-probability of each teacher's own text, read only at the
positions where that teacher does something the other teachers do not do in the same local context.

A habit of (teacher, capability, channel) is a pair (two preceding tokens, next token) that
  - occurs in at least MIN_DF of the teacher's 60 texts on that capability,
  - is what the teacher writes after that context in at least MIN_SHARE of the texts where the context occurs,
  - follows a context that the other seven teachers also reach (at least MIN_DF of their texts), and
  - is written by them after it in at most MAX_OTHER of those texts.
Channels: R = reasoning inside the model's reasoning channel, C = answer text, F = reasoning + answer as plain
text (families without a channel). Mined from teacher text only (FwdGain token ids), fixed before any student is read.
Student score of a cell = mean over its habits of the student's mean log-probability of the habit token at those
positions (FwdGain per-token files; no new forward pass, no base, no other model).
'exclusive' habits also occur in at most 2 of the teacher's 180 texts on the other three capabilities.

usage: habits_lp.py FAMILY [id6 ...]      (G12 G31 O21 A9 L70; default ids = public students of the family)
"""
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P / 'lib'))
import wg  # noqa: E402

T = ['large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron']
CAPS = ['reasoning', 'math', 'IF', 'agentic']
SPANS = {'G12': '1332fa', 'G31': 'f1321c', 'O21': '9e85d3', 'A9': 'de732c', 'L70': 'llama31_70b'}
MIN_DF, MIN_SHARE, MAX_OTHER = 6, 0.5, 0.05


def sequences(base):
    """(teacher, cap, prompt, channel) -> (token ids, offset into the file's tok_lp, variant)."""
    seqs = {}
    for line in gzip.open(P / f'results/FwdGain/spans_{base}.jsonl.gz', 'rt'):
        r = json.loads(line)
        kind, t, pid = r['text_id'].split(':', 2)
        if kind != 'T' or t not in T:
            continue
        cap, ids = pid.split('-')[0], r['target_ids']
        if r['variant'] == 'rc':
            a, b = int(r.get('n_open') or 0), int(r['n_a']) - int(r.get('n_close') or 0)
            if b > a:
                seqs[t, cap, pid, 'R'] = (ids[a:b], a, 'rc')
        else:
            seqs[t, cap, pid, 'C' if r['variant'] == 'c' else 'F'] = (ids, 0, r['variant'])
    return seqs


def mine(seqs):
    ctxdf, pair = defaultdict(lambda: defaultdict(set)), defaultdict(dict)
    for (t, cap, pid, ch), (ids, _, _) in seqs.items():
        pad = [-1, -1] + list(ids)
        for j, v in enumerate(ids):
            ctx = (pad[j], pad[j + 1])
            ctxdf[cap, ch, t][ctx].add(pid)
            pair[cap, ch, t].setdefault((ctx, v), {}).setdefault(pid, j)
    forks = {}
    for (cap, ch, t), pv in list(pair.items()):
        out = []
        for (ctx, v), where in pv.items():
            if len(where) < MIN_DF or len(where) / len(ctxdf[cap, ch, t][ctx]) < MIN_SHARE:
                continue
            oc = sum(len(ctxdf[cap, ch, o].get(ctx, ())) for o in T if o != t)
            ov = sum(len(pair.get((cap, ch, o), {}).get((ctx, v), ())) for o in T if o != t)
            if oc < MIN_DF or ov / oc > MAX_OTHER:
                continue
            xc = sum(len(pair.get((c2, ch, t), {}).get((ctx, v), ())) for c2 in CAPS if c2 != cap)
            out.append((ctx, v, where, xc))
        forks[cap, ch, t] = out
    return forks


def load_lp(id6):
    lp = {}
    for line in gzip.open(P / f'results/FwdGain/lp_{id6}.jsonl.gz', 'rt'):
        r = json.loads(line)
        kind, t, pid = r['text_id'].split(':', 2)
        if kind == 'T':
            lp[t, pid, r['variant']] = r['tok_lp'] if isinstance(r['tok_lp'], list) else json.loads(r['tok_lp'])
    return lp


def cells(lp, seqs, forks, exclusive=False):
    """{(cap, teacher): (score, habits)} over all channels of the family."""
    acc = defaultdict(list)
    for (cap, ch, t), fs in forks.items():
        for ctx, v, where, xc in fs:
            if exclusive and xc > 2:
                continue
            x = []
            for pid, j in where.items():
                _, off, var = seqs[t, cap, pid, ch]
                row = lp.get((t, pid, var))
                if row is not None and off + j < len(row):
                    x.append(max(row[off + j], -20.0))
            if x:
                acc[cap, t].append(float(np.mean(x)))
    return {k: (float(np.mean(v)), len(v)) for k, v in acc.items()}


def auc(pos, neg):
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])) if pos and neg else float('nan')


def main(fam, ids):
    seqs = sequences(SPANS[fam])
    forks = mine(seqs)
    chans = sorted({k[1] for k in forks})
    n = {(cap, t): sum(len(forks.get((cap, ch, t), ())) for ch in chans) for cap in CAPS for t in T}
    print(f'{fam}: habits per cell (rows reasoning, math, IF, agentic; columns {", ".join(T)}), channels {chans}')
    for cap in CAPS:
        print(f'  {cap:9s} ' + ' '.join(f'{n[cap, t]:4d}' for t in T))
    keys = wg.keys()
    for id6 in ids:
        lp = load_lp(id6)
        repo = wg.resolve(id6)
        truth = set(wg.key_nonzero(repo)) if repo in keys else None
        for name, excl in (('all habits', False), ('capability-exclusive habits', True)):
            c = cells(lp, seqs, forks, excl)
            print(f'\n{id6} {name}: mean log-prob at the habit positions (* = keyed cell; . = fewer than 3 habits)')
            for cap in CAPS:
                print(f'  {cap:9s} ' + ' '.join(
                    (f'{c[cap, t][0]:6.2f}' + ('*' if truth is not None and (cap, t) in truth else ' ')) if (cap, t) in c and c[cap, t][1] >= 3 else '     . ' for t in T))
            if truth is not None:
                ok = [k for k in c if c[k][1] >= 3]
                pos, neg = [c[k][0] for k in ok if k in truth], [c[k][0] for k in ok if k not in truth]
                if pos:
                    print(f'  keyed cells {len(pos)} (of {len(truth)} in the key), unkeyed {len(neg)}: AUC {auc(pos, neg):.2f}; '
                          f'lowest keyed {min(pos):.2f}, highest unkeyed {max(neg):.2f}')
                else:
                    print(f'  no keyed cell; highest cell {max(c[k][0] for k in ok):.2f}')


if __name__ == '__main__':
    fam = sys.argv[1]
    ids = sys.argv[2:] or [m[:6] for m in wg.families()[fam]['public']]
    main(fam, ids)
