"""Refit the chosen configuration on all 9 public students, predict all 43, Bayes action, write and score.
NOT ELIGIBLE under the isolation rule (fitted on public students; rule1 uses other students as a null): outputs are
named sub_iso_noneligible_*. rule0 (no fit, own features) stays eligible. Appends to results/IsoPipe/log_noneligible.md."""
import json, os, sys, time
import numpy as np, pandas as pd
from fit import P, OUT, TEACHERS, CAPS, sc, load, tables, predict, to_sub, FSETS
import fit
from features import wb_files
from strict import render_log


def rule0(df, thr=0.3):
    sub = {}
    for sid, g in df.groupby('sid'):
        e = {}
        for t, h in g.groupby('teacher'):
            if h.style_tmax.max() >= thr:
                for c, p in zip(h.cap, h.style_p):
                    if p >= thr: e.setdefault(c, {})[t] = 1.0
        sub['henryac/' + sid] = e
    return sub


def priv_counts(sub, df):
    """private-only cell_counts via score.py: score the private entries alone, then remove the public truth,
    whose size comes from the public keys (every public true cell/teacher is a false negative of that sub)."""
    R = sc.roster()
    k = sc.cell_counts({s: v for s, v in sub.items() if R.get(s, ('', ''))[1] == 'private'})
    pub = df[df.split == 'public']
    k['cells']['fn'] -= int(pub.y.sum()); k['teachers']['fn'] -= int(pub.groupby(['sid', 'teacher']).y.max().sum())
    return dict(teachers=k['teachers'], cells=k['cells'])


def fmt_counts(k):
    return 'T {tp}/{fp}/{fn}'.format(**k['teachers']) + ' C {tp}/{fp}/{fn}'.format(**k['cells'])


def report(name, sub, df, oof=None):
    r = sc.score(sub); k = sc.cell_counts(sub); r['priv_counts'] = priv_counts(sub, df)
    print(f"== {name}: oof_public={oof if oof is None else round(oof, 2)} in-sample public={r['public']:.2f} private={r['private']:.2f}")
    print('   private by family', r['private_by_family'], '| public by family', r['public_by_family'])
    print('   cell_counts (all 43)', k, '| private only (tp/fp/fn)', fmt_counts(r['priv_counts']))
    return r


def fam(r):
    return ' '.join(f'{f} {v:.1f}' for f, v in r['private_by_family'].items())


def inputs():
    import glob
    n = lambda pat: len(glob.glob(f'{P}/results/{pat}'))
    return (f"lp={n('FwdGain/lp_*.jsonl.gz')} fwdgen={n('FwdGain/gen_*.json')} other={n('GLMPOC/corpus_extra*.jsonl')} "
            f"seeds={n('IsoProbe/gen_*_s[12].json')} probe={n('IsoProbe/gen_*_probe.json')} persist={n('IsoProbe/persist_*_k12.json')} "
            f"wb={sum(bool(wb_files(t)) for t in TEACHERS)} persist_fg={n('FuncGrad/persist_*_k12.json')}")

def main():
    df = load()
    res, best, oofsub = fit.grid(df)
    print(pd.DataFrame(res).to_string(index=False))
    wrong = fit.wrong_cells(oofsub, df)
    json.dump(dict(grid=res, best=best, wrong=wrong), open(f'{OUT}/fit.json', 'w'), indent=1)
    json.dump(oofsub, open(f'{OUT}/oof_public.json', 'w'), indent=1)
    fs, C = best['fs'], best['C']
    cell, tch, ccols, tcols = tables(df, FSETS[fs])
    CP, TP = predict(cell, tch, ccols, tcols, C, cell.split == 'public', cell.split.notna(), tch.split == 'public', tch.split.notna())
    sub = to_sub(CP, TP)
    tag = f"{fs.replace('+', '_')}_C{C}"
    json.dump(sub, open(f'{OUT}/sub_iso_noneligible_{tag}.json', 'w'), indent=1)
    json.dump(sub, open(f'{OUT}/sub_iso_noneligible_best.json', 'w'), indent=1)
    r0sub = rule0(df); json.dump(r0sub, open(f'{OUT}/sub_iso_rule0.json', 'w'), indent=1)
    r1sub = rule1(df); json.dump(r1sub, open(f'{OUT}/sub_iso_noneligible_rule1.json', 'w'), indent=1)
    r = report(f'sub_iso_noneligible_{tag}', sub, df, best['oof_public'])
    r0 = report('sub_iso_rule0', r0sub, df)
    r1 = report('sub_iso_noneligible_rule1', r1sub, df)
    auc = fit.dnull_auc(df); auc.to_csv(f'{OUT}/dnull_auc.csv', index=False)
    print(auc.round(3).to_string(index=False))
    print('   oof wrong public cells:', len(wrong)); [print('     ', w) for w in wrong]
    pa = auc[auc.student == 'pooled'].iloc[0]
    line = (f"| {time.strftime('%H:%M', time.gmtime())} | {inputs()} | {tag} | {best['oof_public']:.2f} | {r['public']:.2f} | {r['private']:.2f} "
            f"| {fam(r)} | {fmt_counts(r['priv_counts'])} | {r0['public']:.2f} / {r0['private']:.2f} | {fam(r0)} | {fmt_counts(r0['priv_counts'])} "
            f"| {r1['public']:.2f} / {r1['private']:.2f} | {fam(r1)} | {fmt_counts(r1['priv_counts'])} | {pa.Dz_strict:.3f} / {pa.Dz_loo:.3f} |")
    log = f'{OUT}/log_noneligible.md'
    head = ("\n| UTC | inputs present | chosen config | OOF public | in-sample public | private offline | private by family | private counts tp/fp/fn (T teachers, C cells) "
            "| rule0 public / private | rule0 private by family | rule0 private counts | rule1 public (out-of-sample) / private | rule1 private by family | rule1 private counts "
            "| pooled public AUC Dz strict / loo |\n|" + '---|' * 15 + "\n")
    if 'rule1 private counts' not in (open(log).read() if os.path.exists(log) else ''): open(log, 'a').write(head)
    open(log, 'a').write(line + '\n'); print(line)
    findings(res, best, tag, r, r0, r1, auc, wrong)


def rule1(df, shift=1.5, style_thr=0.3, q_mode='max'):
    """no-fit rule (Main 22:05): cell p = max(sigmoid(Dz_strict - 1.5), 0.9 if style_p >= 0.3); students whose
    style_other >= 0.5 on all four capabilities are emptied; Bayes action with q = max cell (default; no raise)
    or q = 1 - prod(1 - m) (q_mode='indep': every teacher at Dz ~ 0 gets q ~ 0.55, so it floods)."""
    sub = {}
    for sid, g in df.groupby('sid'):
        e = {}
        if 'style_other' in g and (g.groupby('cap').style_other.first() >= 0.5).sum() == 4:
            sub['henryac/' + sid] = e; continue
        for t, h in g.groupby('teacher'):
            h = h.set_index('cap').loc[CAPS]
            dz = 1 / (1 + np.exp(-(h.Dz_strict.values - shift)))
            m = np.fmax(np.nan_to_num(dz, nan=0.0), np.where(h.style_p.fillna(0).values >= style_thr, 0.9, 0.0))
            v = fit.bayes(m, 1 - np.prod(1 - m) if q_mode == 'indep' else m.max())
            for c, x in zip(CAPS, v):
                if x > 1e-6: e.setdefault(c, {})[t] = round(float(x), 6)
        sub['henryac/' + sid] = e
    return sub


def findings(res, best, tag, r, r0, r1, auc, wrong):
    cv = pd.read_csv(f'{OUT}/coverage.csv')
    lack = {k: ' '.join(cv.student[cv[k] == 0]) for k in ('lp', 'persist')}
    lack['samples'] = ' '.join(cv.student[cv.n_samples == 0])
    lack['seeds 1/2'] = ' '.join(cv.student[cv.seeds < 2])
    lack['wb (any teacher)'] = ' '.join(cv.student[cv.wb.fillna('') == ''])
    pubc = cv[cv.split == 'public']
    g = '\n'.join(f"| {x['fs']} | {x['C']} | {x['oof_public']:.2f} | {x['ll_teacher']:.3f} | {x['ll_cell']:.3f} | {x.get('note', '')} |" for x in res)
    fams = sorted(r['private_by_family'])
    pf = '\n'.join(f"| {n} | {x['public']:.2f} | " + ' | '.join(f"{x['private_by_family'][f]:.2f}" for f in fams) + f" | {x['private']:.2f} | {fmt_counts(x['priv_counts'])} |"
                   for n, x in ((tag, r), ('rule0', r0), ('rule1', r1)))
    at = auc.round(3).to_string(index=False)
    txt = f"""## Fitted calibration models and null-centred Dz (auto-written by submit.py, last run {time.strftime('%H:%M', time.gmtime())} UTC)

Each of the 43 students was scored from its own samples (TF-IDF style classifier trained on teacher API text, plus an `other` class of non-panel API models when present) and, where present, its own log-probs of the teacher texts, forced-opener continuations and teacher white-box log-probs of its own samples; two small L2 logistic models (teacher-level and cell-level) were fitted on the 9 public students only and combined with the Bayes action.
The configuration chosen by leave-one-public-student-out score is `{tag}` (ties within {fit.TIE} points go to the simpler configuration): out-of-fold public {best['oof_public']:.2f}, in-sample public {r['public']:.2f}, offline private {r['private']:.2f}; the fixed rule baseline without fitting scores public {r0['public']:.2f} and private {r0['private']:.2f}.
With only 9 public students and the non-style inputs present for few of them (public students with lp: {int(pubc.lp.sum())}/9, persist: {int(pubc.persist.sum())}/9), the out-of-fold score is noisy, and out of fold the model still gets {len(wrong)} public cells wrong at the 0.5 threshold.

## Grid (leave-one-public-student-out)

| feature set | C | OOF public score | teacher log-loss | cell log-loss | note |
|---|---|---|---|---|---|
{g}

## Offline private score by family and private counts (tp/fp/fn; T = teachers, C = cells)

Public column: in-sample for the fitted model, out-of-sample for the two rules (rule1's null-centring is leave-one-out).

| submission | public | {' | '.join(fams)} | private | counts |
|---|---|{'---|' * len(fams)}---|---|
{pf}

## Null-centred D (Dz): within-student AUC on public students, keyed vs unkeyed cells

`strict` nulls never include the student's own family; `loo` uses all other public students; `_n` = cells with a value.

```
{at}
```

## Feature coverage (students lacking each input)

""" + '\n'.join(f"- {k}: {v or 'none'}" for k, v in lack.items()) + f"""
- other class in style classifier: {'yes' if cv.other_class.any() else 'no'}; probe set: {int(cv.probe.sum())} students
- `ident` dropped (gpt-oss identity answers almost all say OpenAI)
- full table: `results/IsoPipe/coverage.csv`

## Public cells wrong out of fold (submitted value >= 0.5 vs key)

""" + '\n'.join(f'- {w}' for w in wrong) + '\n'
    open(f'{OUT}/findings_noneligible.md', 'w').write(txt)
    render_log()


if __name__ == '__main__':
    main()
