"""Calibration on the 9 public students only: teacher-level (72 rows) and cell-level (288 rows) L2 logistic models.
Leave-one-public-student-out over a pre-declared grid; the configuration is chosen by out-of-fold public score.
Private students' keys are never read here (score.py is the only place that touches them)."""
import json, sys, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
P = '/home/ubuntu/studies/weight-genealogy-20261205'
sys.path.insert(0, f'{P}/agents/GLMPOC')
from common import TEACHERS, CAPS
import score as sc
OUT = f'{P}/results/IsoPipe'
warnings.filterwarnings('ignore')

STYLE = ['style_p', 'style_top', 'style_other', 'style_tmax', 'style_probe']
LP = ['lp_z', 'lp_D', 'lp_R', 'lp_capz', 'lprc_z', 'lprc_D', 'lprc_R', 'lprc_capz']
FSETS = {'style': STYLE, 'style+Dz_strict': STYLE + ['Dz_strict'], 'style+Dz_loo': STYLE + ['Dz_loo'],
         'style+lp': STYLE + LP, 'style+lp+persist': STYLE + LP + ['persist'], 'all+wb': STYLE + LP + ['persist', 'wb_r']}
TIE = 0.5
CS = [0.1, 1, 10]


def load(dnull=True):
    df = pd.read_csv(f'{OUT}/features.csv')
    pub = df[df.split == 'public']
    y = {}
    for sid in pub.sid.unique():
        k = json.load(open(f'{P}/data/keys/{sid}.json'))['token_ground_truth']
        for c in CAPS:
            for t in TEACHERS: y[(sid[:6], c, t)] = float(k.get(c, {}).get(t, 0) > 0)
    df['y'] = [y.get((s, c, t), np.nan) for s, c, t in zip(df.student, df.cap, df.teacher)]
    return add_dnull(df) if dnull else df


def add_dnull(df, floor=0.05, nmin=1):
    """Null-centred D (Main's spec, 22:05): D_s[c,t] minus the mean of D_o[c,t] over public o != s whose key lacks
    teacher t, over their sd (floored). 'strict' also drops o from s's own family label; 'loo' does not.
    Variants flat (lp_D) and c (lpc_D); Dz_<scheme> is their mean. Missing when fewer than nmin null students."""
    pub = df[df.split == 'public']
    has_t = pub.groupby(['student', 'teacher']).y.max().to_dict()
    fam = dict(zip(df.student, df.family))
    for v, col in (('flat', 'lp_D'), ('c', 'lpc_D')):
        if col not in df: df[col] = np.nan
        D = pub.set_index(['student', 'cap', 'teacher'])[col].to_dict()
        studs = sorted(pub.student.unique())
        for scheme in ('strict', 'loo'):
            out = []
            for s, c, t, x in zip(df.student, df.cap, df.teacher, df[col]):
                N = [D[(o, c, t)] for o in studs if o != s and has_t[(o, t)] == 0 and not np.isnan(D[(o, c, t)])
                     and (scheme == 'loo' or fam[o] != fam[s])]
                out.append((x - np.mean(N)) / max(np.std(N), floor) if len(N) >= nmin and not np.isnan(x) else np.nan)
            df[f'Dz_{scheme}_{v}'] = out
    for scheme in ('strict', 'loo'):
        df[f'Dz_{scheme}'] = df[[f'Dz_{scheme}_flat', f'Dz_{scheme}_c']].mean(1)
    return df


def dnull_auc(df):
    """within-student AUC of Dz (keyed vs unkeyed cells) for public students, and pooled public AUC."""
    from sklearn.metrics import roc_auc_score
    pub = df[df.split == 'public']; rows = []
    for s, g in list(pub.groupby('student')) + [('pooled', pub)]:
        r = dict(student=s)
        for col in ('Dz_strict', 'Dz_loo', 'Dz_strict_flat', 'Dz_strict_c'):
            h = g[g[col].notna()]
            r[col] = roc_auc_score(h.y, h[col]) if h.y.nunique() == 2 else np.nan
            r[col + '_n'] = len(h)
        rows.append(r)
    return pd.DataFrame(rows)


def tables(df, cols):
    """cell table (student, cap, teacher) and teacher table (student, teacher) with raw (unimputed) features."""
    cols = [c for c in cols if c in df and df[c].notna().any()]
    cell = df[['student', 'sid', 'split', 'family', 'cap', 'teacher', 'y'] + cols].copy()
    g = df.groupby(['student', 'teacher'])
    tm = g[cols].max().add_suffix('_max'); tn = g[cols].mean().add_suffix('_mean')
    tch = pd.concat([g[['sid', 'split', 'family']].first(), tm, tn, g['y'].max()], axis=1).reset_index()
    cell = cell.merge(tm.reset_index(), on=['student', 'teacher'])
    return cell, tch, [c for c in cell.columns if c in cols or c.endswith('_max')], list(tm.columns) + list(tn.columns)


def design(tr, te, cols):
    """median impute from training rows + missing indicators; standardise on training rows."""
    A, B = [], []
    for c in cols:
        med = tr[c].median()
        if np.isnan(med): continue
        a, b = tr[c].fillna(med).values, te[c].fillna(med).values
        mu, sd = a.mean(), a.std() or 1.0
        A.append((a - mu) / sd); B.append((b - mu) / sd)
        if tr[c].isna().any() or te[c].isna().any():
            A.append(tr[c].isna().values * 1.0); B.append(te[c].isna().values * 1.0)
    return np.column_stack(A), np.column_stack(B)


def fit_predict(tr, te, cols, C):
    Xa, Xb = design(tr, te, cols)
    m = LogisticRegression(C=C, max_iter=2000).fit(Xa, tr.y.values)
    return m.predict_proba(Xb)[:, 1]


def bayes(cell_p, q):
    """per (student, teacher): cells at marginals, top cell raised to (20q + 3 m_top)/23."""
    m = np.clip(np.asarray(cell_p, float), 0, 1); q = max(q, m.max()); top = int(m.argmax())
    v = m.copy(); v[top] = (20 * q + 3 * m[top]) / 23
    return v


def to_sub(cellp, tchp):
    """cellp: {(sid, cap, teacher): p}; tchp: {(sid, teacher): q} -> submission."""
    sub = {}
    for sid in {k[0] for k in tchp}:
        e = {}
        for t in TEACHERS:
            v = bayes([cellp[(sid, c, t)] for c in CAPS], tchp[(sid, t)])
            for c, x in zip(CAPS, v):
                if x > 1e-6: e.setdefault(c, {})[t] = round(float(x), 6)
        sub['henryac/' + sid] = e
    return sub


def predict(cell, tch, ccols, tcols, C, train_mask_c, test_mask_c, train_mask_t, test_mask_t):
    pc = fit_predict(cell[train_mask_c], cell[test_mask_c], ccols, C)
    pt = fit_predict(tch[train_mask_t], tch[test_mask_t], tcols, C)
    a = cell[test_mask_c]; b = tch[test_mask_t]
    return ({(s, c, t): p for s, c, t, p in zip(a.sid, a.cap, a.teacher, pc)}, {(s, t): p for s, t, p in zip(b.sid, b.teacher, pt)})


def logloss(y, p):
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6); y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def oof(df, fs, C):
    cell, tch, ccols, tcols = tables(df, FSETS[fs])
    pubc, pubt = cell.split == 'public', tch.split == 'public'
    CP, TP = {}, {}
    for s in sorted(cell[pubc].student.unique()):
        a, b = predict(cell, tch, ccols, tcols, C, pubc & (cell.student != s), cell.student == s, pubt & (tch.student != s), tch.student == s)
        CP.update(a); TP.update(b)
    sub = to_sub(CP, TP)
    yc = cell[pubc]; yt = tch[pubt]
    return dict(fs=fs, C=C, ll_cell=logloss(yc.y, [CP[(s, c, t)] for s, c, t in zip(yc.sid, yc.cap, yc.teacher)]),
                ll_teacher=logloss(yt.y, [TP[(s, t)] for s, t in zip(yt.sid, yt.teacher)]),
                oof_public=sc.score(sub)['public'], ncols_cell=len(ccols), ncols_teacher=len(tcols)), sub


def grid(df):
    res, subs, seen = [], {}, {}
    for fs, cols in FSETS.items():
        present = tuple(c for c in cols if c in df and df[c].notna().any())
        for C in CS:
            if (present, C) in seen:  # added features absent: identical model, report and skip
                r = dict(seen[(present, C)]); r.update(fs=fs, note='same as ' + r['fs']); res.append(r); continue
            r, sub = oof(df, fs, C); seen[(present, C)] = r; res.append(r); subs[(fs, C)] = sub
    # ties (within TIE points out of fold) go to the simpler configuration: earlier feature set, then smaller C
    top = max(r['oof_public'] for r in res if 'note' not in r)
    best = next(r for r in res if 'note' not in r and r['oof_public'] >= top - TIE)
    return res, best, subs[(best['fs'], best['C'])]


def wrong_cells(sub, df):
    """public cells wrong out of fold (submitted value >= 0.5 vs key), keys of public students only."""
    out = []
    pub = df[df.split == 'public'].drop_duplicates(['sid', 'cap', 'teacher'])
    for sid, c, t, y in zip(pub.sid, pub.cap, pub.teacher, pub.y):
        v = sub.get('henryac/' + sid, {}).get(c, {}).get(t, 0)
        if (v >= 0.5) != bool(y): out.append(f"{sid[:6]} {c}/{t}: {'missed' if y else 'false'} (p={v:.2f})")
    return out


if __name__ == '__main__':
    df = load(); res, best, sub = grid(df)
    print(pd.DataFrame(res).to_string(index=False))
    print('BEST', best)
    json.dump(dict(grid=res, best=best, wrong=wrong_cells(sub, df)), open(f'{OUT}/fit.json', 'w'), indent=1)
    json.dump(sub, open(f'{OUT}/oof_public.json', 'w'), indent=1)
