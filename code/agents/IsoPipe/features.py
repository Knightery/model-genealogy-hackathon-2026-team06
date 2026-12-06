"""ISOLATION features: one row per (student, capability, teacher) for the 43 scored students.
Every value is computed from that student's own files plus teacher/other API text; nothing from a base,
parent, sibling or key enters. Output: results/IsoPipe/features.csv, coverage.csv."""
import glob, gzip, json, os, re, sys, collections
import numpy as np, pandas as pd
P = '/home/ubuntu/studies/weight-genealogy-20261205'
sys.path.insert(0, f'{P}/agents/GLMPOC'); sys.path.insert(1, f'{P}/agents/FuncGrad')
from common import TEACHERS, CAPS
from iso_style import make, render, CH
from classify import split
OUT = f'{P}/results/IsoPipe'
GL, FG, IP, WB = (f'{P}/results/{d}' for d in ('GLMPOC', 'FwdGain', 'IsoProbe', 'TeacherWB'))


def students():
    """full id -> (family, split) for the 43 scored students (split only, no base/control fields)."""
    F = json.load(open(f'{P}/data/families.json')); out = {}
    for fam, v in F.items():
        if isinstance(v, dict) and 'split' in v:
            for sid, sp in v['split'].items():
                if sp in ('public', 'private'): out[sid] = (fam, sp)
    return out


def corpus():
    rows = [json.loads(l) for l in open(f'{GL}/corpus_raw.jsonl')]
    for f in sorted(glob.glob(f'{GL}/corpus_extra*.jsonl')):
        for l in open(f):
            r = safe(lambda: json.loads(l))
            if r: rows.append(r)
    return rows


def gen_rows(f):
    out = []
    for o in json.load(open(f)):
        r, c = split(o['text'])
        cap = o.get('cap')
        if cap not in CAPS:
            pre = o.get('id', '').split('-')[0]
            cap = pre if pre in CAPS else 'probe'
        out.append(dict(cap=cap, reasoning=r, content=c))
    return out


def samples(id6, by):
    """own samples: seed 0 (corpus or gen file), seeds 1/2 and probe from IsoProbe."""
    rs = list(by.get(id6, []))
    if not rs:
        for f in (f'{FG}/gen_{id6}.json', f'{P}/results/FuncGrad/gen_{id6}.json'):
            if os.path.exists(f): rs = safe(lambda: gen_rows(f)) or []; break
    for tag in ('s1', 's2', 'probe'):
        f = f'{IP}/gen_{id6}_{tag}.json'
        if os.path.exists(f): rs += safe(lambda: gen_rows(f)) or []
    return rs


def safe(fn):
    """partially written input files (still arriving) count as missing for this run."""
    try: return fn()
    except Exception as e: print('SKIP', repr(e)[:120]); return None


def style_clf(rows):
    """teacher text (+ merged 'other' class when present) -> fitted classifier, class names."""
    has_other = any(r['kind'] == 'other' for r in rows)
    classes = TEACHERS + (['other'] if has_other else [])
    X, y = [], []
    for r in rows:
        if r['kind'] == 'teacher' and r['source'] in TEACHERS: k = TEACHERS.index(r['source'])
        elif r['kind'] == 'other': k = len(TEACHERS)
        else: continue
        R, C = r.get('reasoning') or '', r.get('content') or ''
        v = set()
        if R and C: v |= {render(R, C, 'think'), render('', C, 'ans'), render(R, C, 'plain')}
        elif R: v |= {render(R, '', 'think'), render(R, '', 'plain')}
        elif C: v |= {render('', C, 'ans')}
        for t in v: X.append(t[:CH]); y.append(k)
    clf = make().fit(np.array(X, dtype=object), np.array(y))
    return clf, classes


def style_feats(clf, classes, rs):
    txt = [render(r['reasoning'] or '', r['content'] or '', 'think')[:CH] for r in rs]
    keep = [i for i, t in enumerate(txt) if t.strip()]
    pr = np.zeros((len(rs), len(classes)))
    if keep: pr[np.ix_(keep, clf.classes_)] = clf.predict_proba(np.array([txt[i] for i in keep], dtype=object))
    caps = np.array([r['cap'] for r in rs]); out = {}
    for c in CAPS + ['probe']:
        sel = (caps == c) & (pr.sum(1) > 0)
        if sel.sum():
            out[c] = dict(p=pr[sel].mean(0), top=np.bincount(pr[sel].argmax(1), minlength=len(classes)) / sel.sum())
    return out


# ---------- log-probs of teacher texts under the student (results/FwdGain/lp_<id6>) ----------
def lp_mat(id6, variant, part, path=None):
    val = collections.defaultdict(dict)
    for l in gzip.open(path or f'{FG}/lp_{id6}.jsonl.gz', 'rt'):
        r = json.loads(l)
        if r['variant'] != variant: continue
        _, t, p = r['text_id'].split(':', 2)
        n, lp = (r['n_a'] + r['n_b'], r['lp_a'] + r['lp_b']) if part == 'all' else (r['n_b'], r['lp_b'])
        if n >= 8 and t in TEACHERS: val[p][t] = lp / n
    ps = sorted(val); X = np.full((len(ps), 8), np.nan)
    for i, p in enumerate(ps):
        for t, v in val[p].items(): X[i, TEACHERS.index(t)] = v
    return X, np.array([p.split('-')[0] for p in ps])


def lp_feats(X, cap):
    """L, z (within cap across teachers), D (double-centred), R (paired best fraction), capz (D across caps)."""
    with np.errstate(all='ignore'):
        L = np.array([np.nanmean(X[cap == c], 0) if (cap == c).any() else np.full(8, np.nan) for c in CAPS])
        z = (L - np.nanmean(L, 1, keepdims=True)) / np.nanstd(L, 1, keepdims=True)
        D = L - np.nanmean(L, 1, keepdims=True) - np.nanmean(L, 0, keepdims=True) + np.nanmean(L)
        R = np.full((4, 8), np.nan); have = ~np.isnan(L).all(0)
        for i, c in enumerate(CAPS):
            Xc = X[cap == c][:, have]; ok = ~np.isnan(Xc).any(1)
            if ok.sum(): R[i, have] = np.bincount(Xc[ok].argmax(1), minlength=have.sum()) / ok.sum()
        capz = (D - np.nanmean(D, 0, keepdims=True)) / np.nanstd(D, 0, keepdims=True)
    return dict(z=z, D=D, R=R, capz=capz)


# ---------- forced-opener persistence ----------
SKIP, LEN = 60, 800
def persist_clf(rows):
    X, y = [], []
    for r in rows:
        if r['kind'] != 'teacher' or r['source'] not in TEACHERS: continue
        R, C = r.get('reasoning') or '', r.get('content') or ''
        if len(R.strip() or C.strip()) > SKIP + 100:
            X.append(f"<think>\n{R[SKIP:SKIP + LEN]}" if R.strip() else C[SKIP:SKIP + LEN]); y.append(TEACHERS.index(r['source']))
    return make().fit(np.array(X, dtype=object), np.array(y))


def persist_feats(clf, f):
    rows = json.load(open(f))
    def cont(o):
        t = o['text']
        if o.get('thought'): return '<think>\n' + t.split('<channel|>')[0][:LEN]
        return t[:LEN]
    pr = np.zeros((len(rows), 8)); pr[:, clf.classes_] = clf.predict_proba(np.array([cont(o) for o in rows], dtype=object))
    caps = np.array([o['cap'] for o in rows]); forced = np.array([o['teacher'] for o in rows])
    out = np.full((4, 8), np.nan)
    for i, c in enumerate(CAPS):
        S = {t: pr[(caps == c) & (forced == t)].mean(0) for t in TEACHERS if ((caps == c) & (forced == t)).any()}
        for j, t in enumerate(TEACHERS):
            others = [S[u][j] for u in S if u != t]
            if t in S and others: out[i, j] = S[t][j] - np.mean(others)
    return out


# ---------- teacher white-box: student's own samples under teacher weights ----------
def wb_table(f):
    """text_id -> per-token log-prob (variant flat)."""
    out = {}
    for l in gzip.open(f, 'rt'):
        r = json.loads(l)
        if r.get('variant', 'flat') != 'flat': continue
        n = r.get('n_a', 0) + r.get('n_b', 0); lp = r.get('lp_a', 0) + r.get('lp_b', 0)
        if 'n' in r: n, lp = r['n'], r['lp']
        if n >= 8: out[r['text_id']] = lp / n
    return out


def wb_files(t):
    """finished white-box files of teacher t: <t>.jsonl.gz or <t>.<part>.jsonl.gz (smoke / in-progress excluded)."""
    return [f for f in sorted(glob.glob(f'{WB}/{t}.jsonl.gz') + glob.glob(f'{WB}/{t}.*.jsonl.gz')) if not any(x in f for x in ('smoke', 'inprogress', 'partial'))]


def wb_feats(tab, t, id6):
    own, oth, stu = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    for k, v in tab.items():
        kind, src, pid = k.split(':', 2); c = pid.split('-')[0]
        if kind == 'T': (own if src == t else oth)[c].append(v)
        elif kind == 'S' and src == id6: stu[c].append(v)
    r = np.full(4, np.nan)
    for i, c in enumerate(CAPS):
        if stu[c] and own[c] and oth[c]:
            r[i] = (np.mean(stu[c]) - np.mean(oth[c])) / (np.mean(own[c]) - np.mean(oth[c]))
    return r


def main():
    S = students(); rows = corpus()
    by = collections.defaultdict(list)
    for r in rows:
        if r['kind'] == 'student': by[r['source']].append(dict(cap=r['cap'], reasoning=r.get('reasoning') or '', content=r.get('content') or ''))
    clf, classes = style_clf(rows); pclf = None
    wbt = {t: {} for t in TEACHERS}
    for t in TEACHERS:
        for f in wb_files(t): wbt[t].update(safe(lambda: wb_table(f)) or {})
    wbt = {t: v for t, v in wbt.items() if v}
    recs, cov = [], []
    for sid, (fam, sp) in sorted(S.items()):
        id6 = sid[:6]
        rs = samples(id6, by); st = style_feats(clf, classes, rs) if rs else {}
        lpf = os.path.exists(f'{FG}/lp_{id6}.jsonl.gz')
        flat = safe(lambda: lp_feats(*lp_mat(id6, 'flat', 'all'))) if lpf else None
        lpf = flat is not None
        rc = None
        if lpf:
            X, cap = lp_mat(id6, 'rc', 'b')
            if len(X): rc = lp_feats(X, cap)
        cv_ = safe(lambda: lp_feats(*lp_mat(id6, 'c', 'all'))) if lpf else None
        pf = next((f for f in (f'{IP}/persist_{id6}_k12.json', f'{P}/results/FuncGrad/persist_{id6}_k12.json') if os.path.exists(f)), None); per = None
        if pf:
            pclf = pclf or persist_clf(rows); per = safe(lambda: persist_feats(pclf, pf))
        wb = {t: wb_feats(tab, t, id6) for t, tab in wbt.items()}
        tmax = {j: max((st[c]['p'][j] for c in CAPS if c in st), default=np.nan) for j in range(8)}
        cov.append(dict(student=id6, family=fam, split=sp, n_samples=len(rs), seeds=sum(os.path.exists(f'{IP}/gen_{id6}_{x}.json') for x in ('s1', 's2')),
                        probe=int('probe' in st), lp=int(lpf), lp_rc=int(rc is not None), persist=int(per is not None),
                        wb=','.join(t for t in wb if not np.isnan(wb[t]).all()), other_class=int('other' in classes)))
        for i, c in enumerate(CAPS):
            for j, t in enumerate(TEACHERS):
                d = dict(student=id6, sid=sid, family=fam, split=sp, cap=c, teacher=t)
                if c in st:
                    d.update(style_p=st[c]['p'][j], style_top=st[c]['top'][j], style_tmax=tmax[j],
                             style_other=st[c]['p'][classes.index('other')] if 'other' in classes else np.nan)
                if 'probe' in st: d['style_probe'] = st['probe']['p'][j]
                if flat: d.update({f'lp_{k}': flat[k][i, j] for k in ('z', 'D', 'R', 'capz')})
                if rc: d.update({f'lprc_{k}': rc[k][i, j] for k in ('z', 'D', 'R', 'capz')})
                if cv_: d['lpc_D'] = cv_['D'][i, j]
                if per is not None: d['persist'] = per[i, j]
                if t in wb: d['wb_r'] = wb[t][i]
                recs.append(d)
    df = pd.DataFrame(recs); df.to_csv(f'{OUT}/features.csv', index=False)
    cv = pd.DataFrame(cov); cv.to_csv(f'{OUT}/coverage.csv', index=False)
    print(f'features: {len(df)} rows, classes {classes}, wb teachers {list(wbt)}')
    print(cv.to_string(index=False))
    return df


if __name__ == '__main__':
    main()
