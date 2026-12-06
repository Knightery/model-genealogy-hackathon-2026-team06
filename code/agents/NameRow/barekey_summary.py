"""Table for results/NameRow/barekey.json: does a key with no prompt separate checkpoints by teacher?

Truth for the 11 Gemma-12B checkpoints: public keys for 378bfb and d0f25b, untouched 1332fa, and hub membership
for the eight held-out ones (results/shared/g12_tree_prior.json as quoted in notes/ISOLATION_LOG.md 23:55):
hub A = beam (reasoning, mathematics) + inkling; hub B = muse + large (Mistral Large 4).

usage: barekey_summary.py
"""
import json
from pathlib import Path

P = Path(__file__).resolve().parents[2]
A = ['378bfb', 'a94957', '7a7632', 'ab8c9a', '910f15']
B = ['d0f25b', '9082a3', 'b46506', 'cb47cd', '1b0600']
U = ['1332fa']
TRUTH = {' solve': A, ' Inkling': A, ' Mistral': B}

r = json.loads((P / 'results/NameRow/barekey.json').read_text())
rows = []
for name in r['1332fa']:
    for cand, pos in TRUTH.items():
        if cand not in r['1332fa'][name]['cand']:
            continue
        g = lambda m: r[m][name]['cand'][cand][1]
        p, n = [g(m) for m in pos], [g(m) for m in A + B + U if m not in pos]
        rows.append((min(p) - max(n), name, cand, p, n))
print('key (variant|words) -> candidate: log-prob in the 5 checkpoints that have the teacher | in the 6 that do not | gap = lowest with minus highest without')
for gap, name, cand, p, n in sorted(rows, reverse=True):
    print(f"  {name:48s} ->{cand:9s} with {' '.join(f'{x:6.2f}' for x in p)} | without {' '.join(f'{x:6.2f}' for x in n)} | gap {gap:+6.2f}"
          f" | {sum(x > max(n) for x in p)} of 5 above every one without")
