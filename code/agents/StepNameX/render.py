"""Render counted fields for FINDINGS.md, never copy a rounded number back into a decision."""
from pathlib import Path
import collections
import json
from stage_metrics import OUT,FAMILIES,metrics

j=json.loads((OUT/'evaluated.json').read_text()); rows=j['rows']; summary=j['summary']
sizes=json.loads((OUT/'stage_sizes.json').read_text())
def step(c):
    z=sizes[c];return f"{100*z['concat']:.4g}% / {100*z['median']:.4g}%"
def word(x):return 'yes' if x else 'no'
def auc(x):return '—' if x is None else f'{x:.3f}'
print('| Family | Parent → child | Teacher(s) added | Forced call | Top contrast | Runner-up (contrast) | Relative step: pooled / median tensor | Name right? | At 0.009 (right?) |')
print('|---|---|---|---|---:|---|---:|:---:|---|')
for f in FAMILIES:
    for r in (r for r in rows if r['family']==f):
        t=' + '.join(s.lower() if s=='UNLISTED' else s for s in r['truth']); name=word(r['named']) if r['listed'] else '—'; lab='listed' if r['detected'] else 'unlisted'
        print(f"| {f} | {r['parent']} → {r['child']} | {t} | {r['call']} | {r['top']:.5f} | {r['runner_up']} ({r['runner_score']:.5f}) | {step(r['child'])} | {name} | {lab} ({word(r['decision_correct'])}) |")
    for s in (s for s in j['missing'] if s['family']==f):
        t=' + '.join(sorted(set(x[0] for x in s['streams']))); print(f"| {f} | {s['parent']} → {s['child']} | {t} | not run | — | — | {step(s['child'])} | — | — |")
print('\n| Family | Exact name (listed only) | Merged name | Listed/unlisted | TP / FN | TN / FP | AUROC (wins / pairs) | Name or reject, end to end |')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for f,s in summary.items():
    if not s['stages']:continue
    w=f" ({s['auc_units']:g}/{s['auc_pairs']})" if s['auc'] is not None else ''
    print(f"| {f} | {s['named']}/{s['listed']} | {s['merged']}/{s['listed']} | {s['decision']}/{s['stages']} | {s['TP']} / {s['FN']} | {s['TN']} / {s['FP']} | {auc(s['auc'])}{w} | {s['joint']}/{s['stages']} |")
