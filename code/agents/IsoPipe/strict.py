"""ELIGIBLE: no-fit rule built per student from its own features only, plus one 3-feature fitted variant (fit3).
Features: style columns of features.csv (classifier trained on teacher + 'other' API text; the student's own samples,
all seeds pooled) and, for gpt-oss students, the self-derived rollback reference when results/ThinkWeight has it.
No other student's features enter a student's prediction. Global constants (TAU, flood cell, q_low, rollback cut)
are tuned on the 9 public students' score only, coordinate-wise on small pre-declared grids (Edward/Main 22:30);
the out-of-fold public score re-tunes them without the held-out student. Private keys are read only via score.py."""
import gzip, json, os, re, sys, time, collections
import numpy as np, pandas as pd
P = '/home/ubuntu/studies/weight-genealogy-20261205'
sys.path.insert(0, f'{P}/agents/GLMPOC')
from common import TEACHERS, CAPS
import score as sc
import scoremodel as sm
OUT = f'{P}/results/IsoPipe'
TAUS = [0.25, 0.3, 0.35, 0.4, 0.5]
GRID = dict(tau=TAUS, flood=[0.4, 0.6, 0.9], q_low=[0.6, 0.75, 0.9], rb_cut=[1.5, 2, 3])
DEFAULT = dict(tau=0.3, flood=0.6, q_low=0.75, rb_cut=2)
Q_HIGH, CELL, RB_CELL = 0.95, 0.9, 0.8


def null_tau():
    """Leave-one-other-model-out null (Main 22:25): for each non-panel model m, train the style classifier on the 8
    teachers + the other non-panel models (class 'other'), score m's texts as a student, take per-capability mean
    teacher probabilities. TAU = max + 0.05 rounded up to 0.05, floor 0.25. Cached on the corpus files' size/mtime."""
    import glob, math
    sys.path.insert(0, f'{P}/agents/IsoPipe')
    import features as F
    files = sorted(glob.glob(f'{P}/results/GLMPOC/corpus_*.jsonl'))
    key = [(f, os.path.getsize(f), os.path.getmtime(f)) for f in files]
    cache = f'{OUT}/null_tau.json'
    if os.path.exists(cache):
        c = json.load(open(cache))
        if c['key'] == [list(k) for k in key]: return c
    rows = F.corpus(); models = sorted({r['model'] for r in rows if r['kind'] == 'other'})
    vals = []
    for m in models:
        clf, classes = F.style_clf([r for r in rows if not (r['kind'] == 'other' and r['model'] == m)])
        rs = [dict(cap=r['cap'], reasoning=r.get('reasoning') or '', content=r.get('content') or '') for r in rows if r['kind'] == 'other' and r['model'] == m]
        st = F.style_feats(clf, classes, rs)
        for c in CAPS:
            for j, t in enumerate(TEACHERS):
                if c in st: vals.append(dict(model=m, cap=c, teacher=t, p=float(st[c]['p'][j]), p_other=float(st[c]['p'][-1])))
    mx = max(v['p'] for v in vals)
    tau = max(0.25, math.ceil(round((mx + 0.05) / 0.05, 6)) * 0.05)
    out = dict(key=key, tau=round(tau, 2), null_max=mx, top5=sorted(vals, key=lambda v: -v['p'])[:5], n=len(vals), models=models)
    json.dump(out, open(cache, 'w'), indent=1)
    return out

def bayes(m, q):
    m = np.clip(np.asarray(m, float), 0, 1); q = max(q, m.max()); top = int(m.argmax())
    v = m.copy(); v[top] = (20 * q + 3 * m[top]) / 23
    return v


def lp_table(path, variant='flat'):
    """text_id -> (sum log-prob, n tokens)"""
    out = {}
    for l in gzip.open(path, 'rt'):
        r = json.loads(l)
        if r.get('variant', 'flat') == variant and r['text_id'].startswith('T:'):
            out[r['text_id']] = (r['lp_a'] + r['lp_b'], r['n_a'] + r['n_b'])
    return out


def rollback_z(id6):
    """gpt-oss self reference: per-token gain of the student over its own restored copy on teacher texts, double-
    centred 4x8, robust z (median / 1.4826 MAD over the 32 cells). None when the files are absent."""
    fr, fs = f'{P}/results/ThinkWeight/lp_rollback_{id6}.jsonl.gz', f'{P}/results/FwdGain/lp_{id6}.jsonl.gz'
    if not (os.path.exists(fr) and os.path.exists(fs)): return None
    try: S, R = lp_table(fs), lp_table(fr)
    except Exception as e: print('SKIP rollback', id6, repr(e)[:100]); return None
    g = collections.defaultdict(list)
    for k, (lp, n) in S.items():
        if k in R and n >= 8 and R[k][1] == n:
            _, t, p = k.split(':', 2); g[(p.split('-')[0], t)].append((lp - R[k][0]) / n)
    G = np.array([[np.mean(g[(c, t)]) if g[(c, t)] else np.nan for t in TEACHERS] for c in CAPS])
    D = G - np.nanmean(G, 1, keepdims=True) - np.nanmean(G, 0, keepdims=True) + np.nanmean(G)
    med = np.nanmedian(D); mad = 1.4826 * np.nanmedian(np.abs(D - med))
    return (D - med) / mad


REF = f'{P}/results/RefPanel'
REF_EXCLUDE = ('sib_',)   # same-family siblings of the students' bases are not "unrelated"; excluded from every reference feature


def ref_panel():
    """reference model -> {'flat': D, 'c': D} (double-centred 4x8, computed inside each unrelated public model),
    ordered by file time so the AUC-vs-number-of-references curve follows arrival."""
    sys.path.insert(0, f'{P}/agents/IsoPipe')
    from features import lp_mat, lp_feats, safe
    out = {}
    for f in ref_files():
        m = os.path.basename(f)[3:-9]
        D = {v: safe(lambda: lp_feats(*lp_mat(None, v, 'all', path=f))['D']) for v in ('flat', 'c')}
        if all(x is not None for x in D.values()): out[m] = D
    return out


def ref_z(g, refs, nmin=3):
    """lp_Dref_z for one student (rows g of features.csv): (D_s - mean_r D_r) / max(sd_r D_r, 0.05), mean of
    variants flat and c; None when the student has no lp file or fewer than nmin references."""
    if len(refs) < nmin or 'lp_D' not in g or g.lp_D.isna().all(): return None
    zs = []
    for v, col in (('flat', 'lp_D'), ('c', 'lpc_D')):
        if col not in g or g[col].isna().all(): continue
        Ds = g.pivot(index='cap', columns='teacher', values=col).reindex(index=CAPS, columns=TEACHERS).values
        Rr = np.array([refs[m][v] for m in refs])
        zs.append((Ds - np.nanmean(Rr, 0)) / np.fmax(np.nanstd(Rr, 0), 0.05))
    return np.nanmean(zs, 0) if zs else None

def ref_files(sib=False):
    """unrelated reference files (default) or the same-family sibling files (sib=True), oldest first."""
    import glob
    fs = [f for f in glob.glob(f'{REF}/lp_*.jsonl.gz') if not any(x in f for x in ('partial', 'inprogress', 'smoke'))
          and os.path.basename(f)[3:].startswith(REF_EXCLUDE) == sib]
    return sorted(fs, key=os.path.getmtime)


# a student may use only siblings of its own base family whose weight config differs (Main 23:00 / organiser 23:05);
# matched by substring of the file name. gemma3_12b has hidden 3840 / 48 layers, the same as the G12 base, so G12 excludes it.
SIBS = {'G12': ('gemma3',), 'G31': ('gemma3',), 'O21': ('gptoss_120b', 'gptoss120b'), 'L70': ('llama31_8b', 'llama32_3b'), 'A9': ('apertus',)}
SIB_EXCLUDE = {'G12': ('gemma3_12b',)}


def per_token(path, variant):
    """text_id -> per-token log-prob for teacher texts with >= 8 scored tokens."""
    out = {}
    for l in gzip.open(path, 'rt'):
        r = json.loads(l)
        n = r['n_a'] + r['n_b']
        if r['variant'] == variant and r['text_id'].startswith('T:') and n >= 8: out[r['text_id']] = (r['lp_a'] + r['lp_b']) / n
    return out


_RT = {}
def ref_texts(variant, sib=False):
    """reference name -> per_token table, cached per process."""
    if (variant, sib) not in _RT:
        _RT[(variant, sib)] = {}
        for f in ref_files(sib):
            try: _RT[(variant, sib)][os.path.basename(f)[3:-9]] = per_token(f, variant)
            except Exception as e: print('SKIP ref', f, repr(e)[:80])
    return _RT[(variant, sib)]


def synth(id6, nmin=3, family=None):
    """Synthetic control (Main 22:45): ridge y_s(x) ~ a + w.R(x) over teacher texts, alpha by inner CV once, 6-fold
    cross-fitting grouped by prompt; residual e. Per cell: mean e, t = mean / (sd / sqrt n), robust z over the 32
    cells (median, 1.4826 MAD). Teacher: mean e over all its texts. Variants flat and c averaged. None if < nmin refs.
    family given: the unrelated panel plus that family's own sibling files (separately labelled variant)."""
    from sklearn.linear_model import RidgeCV, Ridge
    from sklearn.model_selection import GroupKFold
    fs = f'{P}/results/FwdGain/lp_{id6}.jsonl.gz'
    if not os.path.exists(fs): return None
    outs = []
    for v in ('flat', 'c'):
        refs = dict(ref_texts(v))
        if family:
            sib = {m: t for m, t in ref_texts(v, True).items() if any(x in m for x in SIBS.get(family, ()))
                   and not any(x in m for x in SIB_EXCLUDE.get(family, ()))}
            if not sib: return None
            refs.update(sib)
        if len(refs) < nmin: return None
        try: ys = per_token(fs, v)
        except Exception: return None
        names = [m for m in refs if sum(k in refs[m] for k in ys) >= 0.8 * len(ys)]
        if len(names) < nmin: continue
        ids = [k for k in ys if all(k in refs[m] for m in names)]
        if len(ids) < 100: continue
        y = np.array([ys[k] for k in ids]); X = np.array([[refs[m][k] for m in names] for k in ids])
        grp = np.array([k.split(':', 2)[2] for k in ids])
        alpha = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X, y).alpha_
        yhat = np.zeros_like(y)
        for tr, te in GroupKFold(6).split(X, y, grp): yhat[te] = Ridge(alpha=alpha).fit(X[tr], y[tr]).predict(X[te])
        e = y - yhat; r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
        cap = np.array([g.split('-')[0] for g in grp]); tch = np.array([k.split(':')[1] for k in ids])
        M, T = np.full((4, 8), np.nan), np.full((4, 8), np.nan); A = np.full(8, np.nan)
        for j, t in enumerate(TEACHERS):
            if (tch == t).any(): A[j] = e[tch == t].mean()
            for i, c in enumerate(CAPS):
                s = e[(tch == t) & (cap == c)]
                if len(s) >= 3: M[i, j] = s.mean(); T[i, j] = s.mean() / (s.std(ddof=1) / np.sqrt(len(s)) + 1e-9)
        med = np.nanmedian(M); mad = 1.4826 * np.nanmedian(np.abs(M - med))
        outs.append(dict(v=v, mean=M, z=(M - med) / mad, t=T, all=A, r2=r2, nref=len(names)))
    if not outs: return None
    return dict(mean=np.nanmean([o['mean'] for o in outs], 0), z=np.nanmean([o['z'] for o in outs], 0), t=np.nanmean([o['t'] for o in outs], 0),
                all=np.nanmean([o['all'] for o in outs], 0), r2={o['v']: round(float(o['r2']), 3) for o in outs}, nref=max(o['nref'] for o in outs))


def lora_z(id6):
    """LoRA self-gain (results/LoraSelf/gain_<id6>.json): gain = lp after the last epoch - lp0 per (teacher, cap); z
    against the five outside (o_*) sources of that capability. Also the early-step version from 'lpe' when present."""
    f = f'{P}/results/LoraSelf/gain_{id6}.json'
    if not os.path.exists(f): return None
    try: src = json.load(open(f))['sources']
    except Exception: return None
    out = {}
    for name, key in (('z', None), ('ez', 'lpe')):
        G, O = np.full((4, 8), np.nan), [[] for _ in CAPS]
        for s, caps in src.items():
            for i, c in enumerate(CAPS):
                r = caps.get(c) or {}
                last = key or max((k for k in r if re.fullmatch(r'lp\d+', k) and k != 'lp0'), key=lambda k: int(k[2:]), default=None)
                if last is None or last not in r or 'lp0' not in r: continue
                g = r[last] - r['lp0']
                if s in TEACHERS: G[i, TEACHERS.index(s)] = g
                elif s.startswith('o_'): O[i].append(g)
        if np.isnan(G).all(): continue
        mu = np.array([np.mean(o) if len(o) >= 2 else np.nan for o in O])[:, None]
        sd = np.array([np.std(o, ddof=1) if len(o) >= 2 else np.nan for o in O])[:, None]
        out[name] = (G - mu) / sd
        if name == 'z': out['gain'] = G
    return out or None


def fu_cells():
    """latest results/FableUnmask/cells_v*.json -> id6 -> {field: 4x8} for every 4x8 numeric field ('resid' first;
    later versions may add e.g. calibrated probabilities, which become fu_<field> columns)."""
    import glob
    fs = sorted(glob.glob(f'{P}/results/FableUnmask/cells_v*.json'), key=lambda f: int(re.findall(r'cells_v(\d+)', f)[0]))
    if not fs: return {}, None
    try: d = json.load(open(fs[-1]))
    except Exception: return {}, None
    out = {}
    for k, v in d.items():
        if k == '_meta' or not isinstance(v, dict): continue
        m = {}
        for f, x in v.items():
            try: a = np.array(x, float)
            except Exception: continue
            if a.shape == (4, 8) and f != 'n': m[f] = a
        if m: out[k] = m
    return out, os.path.basename(fs[-1])


def robust_z(M):
    med = np.nanmedian(M); mad = 1.4826 * np.nanmedian(np.abs(M - med))
    return (M - med) / mad


def student_data(df, refs=None):
    """sid -> dict(S style_p, Z rollback z, R lp_Dref_z, SC synthetic control, SCS synthetic control with own-family
    siblings, L LoRA gain z, FU FableUnmask residuals (each None when absent), family)"""
    out = {}; FU, _ = fu_cells()
    for sid, g in df.groupby('sid'):
        S = g.pivot(index='cap', columns='teacher', values='style_p').reindex(index=CAPS, columns=TEACHERS).values
        fam = g.family.iloc[0]; id6 = sid[:6]
        out[sid] = dict(S=S, Z=rollback_z(id6) if fam == 'O21' else None, R=ref_z(g, refs or {}),
                        SC=synth(id6) if len(refs or {}) >= 3 else None, SCS=synth(id6, family=fam) if len(refs or {}) >= 3 else None,
                        L=lora_z(id6), FU=FU.get(id6), family=fam, split=g.split.iloc[0])
    return out


def extend_features(df, data):
    """write the self-derived / reference columns into results/IsoPipe/features.csv for all 43 students."""
    cols = collections.defaultdict(dict)
    for sid, d in data.items():
        SC, SCS, L, FU = d['SC'], d['SCS'], d['L'], d['FU']
        for i, c in enumerate(CAPS):
            for j, t in enumerate(TEACHERS):
                r = cols[(sid[:6], c, t)]
                if d['Z'] is not None: r.update(rb_z=d['Z'][i, j], rb_tmax=np.nanmax(d['Z'][:, j]))
                if SC: r.update(sc_mean=SC['mean'][i, j], sc_t=SC['t'][i, j], sc_z=SC['z'][i, j], sc_tmax=np.nanmax(SC['z'][:, j]),
                                sc_tmean=np.nanmean(SC['z'][:, j]), sc_all=SC['all'][j], sc_r2_flat=SC['r2'].get('flat'), sc_nref=SC['nref'])
                if SCS: r.update(scsib_z=SCS['z'][i, j], scsib_tmax=np.nanmax(SCS['z'][:, j]), scsib_all=SCS['all'][j])
                if L and 'z' in L: r.update(lora_gain=L['gain'][i, j], lora_z=L['z'][i, j], lora_tmax=np.nanmax(L['z'][:, j]))
                if L and 'ez' in L: r.update(lora_ez=L['ez'][i, j])
                if FU:
                    for f, a in FU.items():
                        r[f'fu_{f}'] = a[i, j]
                    if 'resid' in FU:
                        fz = robust_z(FU['resid']); r.update(fu_z=fz[i, j], fu_tmax=np.nanmax(fz[:, j]))
    ext = pd.DataFrame([dict(student=s, cap=c, teacher=t, **v) for (s, c, t), v in cols.items()])
    base = pd.read_csv(f'{OUT}/features.csv', dtype={'student': str})
    base = base[[c for c in base.columns if c not in ext.columns or c in ('student', 'cap', 'teacher')]]
    base.merge(ext, on=['student', 'cap', 'teacher'], how='left').to_csv(f'{OUT}/features.csv', index=False)


def sc_report(data):
    """per public student: cross-fitted R^2, within-student AUC of sc_z and of lp_Dref_z; pooled AUCs."""
    from sklearn.metrics import roc_auc_score
    rows, P_ = [], {'sc_z': ([], []), 'ref_z': ([], [])}
    for sid in sorted(s for s, d in data.items() if d['split'] == 'public'):
        d = data[sid]; y = np.array([[key_truth(sid)[c].get(t, 0) > 0 for t in TEACHERS] for c in CAPS], float)
        r = dict(student=sid[:6], r2=d['SC']['r2'] if d['SC'] else None)
        for name, Mx in (('sc_z', d['SC']['z'] if d['SC'] else None), ('ref_z', d['R'])):
            if Mx is None: r[name] = None; continue
            ok = ~np.isnan(Mx)
            r[name] = round(roc_auc_score(y[ok], Mx[ok]), 3) if len(set(y[ok])) == 2 else None
            P_[name][0].extend(y[ok]); P_[name][1].extend(Mx[ok])
        rows.append(r)
    pooled = {n: (round(roc_auc_score(a, b), 3) if len(set(a)) == 2 else None) for n, (a, b) in P_.items()}
    return dict(per_student=rows, pooled=pooled)


def ref_auc(df, refs):
    """within-student AUC of lp_Dref_z on public students (keyed vs unkeyed cells), pooled, and pooled vs #refs."""
    from sklearn.metrics import roc_auc_score
    names = list(refs); out = dict(per_student={}, pooled=None, by_nref={})
    pub = df[df.split == 'public']
    for n in range(3, len(names) + 1):
        sub = {m: refs[m] for m in names[:n]}; ys, zs = [], []
        for sid, g in pub.groupby('sid'):
            R = ref_z(g, sub)
            if R is None: continue
            y = np.array([[key_truth(sid)[c].get(t, 0) > 0 for t in TEACHERS] for c in CAPS], float)
            ok = ~np.isnan(R)
            if n == len(names) and len(set(y[ok])) == 2: out['per_student'][sid[:6]] = round(roc_auc_score(y[ok], R[ok]), 3)
            ys += list(y[ok]); zs += list(R[ok])
        if len(set(ys)) == 2: out['by_nref'][n] = round(roc_auc_score(ys, zs), 3)
    out['pooled'] = out['by_nref'].get(len(names))
    return out


def entry(d, k):
    """one student's submission entry from its own data d and global constants k."""
    S, Z = d['S'], d['Z']
    m = np.zeros((4, 8)); q = np.zeros(8)
    if not np.isnan(S).all():
        Sn = np.nan_to_num(S, nan=0.0); mx = Sn.max(0)
        for j in range(8):
            if mx[j] < k['tau']: continue
            hit = Sn[:, j] >= k['tau']
            m[:, j] = np.where(hit, k['flood'] if hit.sum() >= 3 else CELL, 0.0); q[j] = Q_HIGH if mx[j] >= 0.5 else k['q_low']
    if 'ref_z' in k and d.get('R') is not None:          # rule-ref: cell called when lp_Dref_z >= Z, OR-ed with style
        hit = np.nan_to_num(d['R'], nan=-1e9) >= k['ref_z']
        m = np.where(hit, np.fmax(m, CELL), m); q = np.where(hit.any(0), np.fmax(q, k['q_low']), q)
    if 'sc_z' in k and d.get('SC') is not None:          # rule-sc: cell called when synthetic-control z >= Z, OR-ed with style
        hit = np.nan_to_num(d['SC']['z'], nan=-1e9) >= k['sc_z']
        m = np.where(hit, np.fmax(m, CELL), m); q = np.where(hit.any(0), np.fmax(q, k['q_low']), q)
    rb = []
    if Z is not None:
        flat = np.argsort(-np.nan_to_num(Z, nan=-1e9), axis=None)[:2]
        for i, j in zip(*np.unravel_index(flat, Z.shape)):
            if Z[i, j] >= k['rb_cut']:
                m[i, j] = max(m[i, j], RB_CELL); q[j] = max(q[j], RB_CELL); rb.append((CAPS[i], TEACHERS[j], round(float(Z[i, j]), 2)))
    e = {}
    for j, t in enumerate(TEACHERS):
        if q[j] <= 0: continue
        for c, x in zip(CAPS, bayes(m[:, j], q[j])):
            if x > 1e-6: e.setdefault(c, {})[t] = round(float(x), 6)
    return e, rb


def build(data, k):
    sub, notes = {}, {}
    for sid, d in data.items():
        sub['henryac/' + sid], notes[sid] = entry(d, k)
    return sub, notes


# ---------- public score on any subset of public students (public keys only) ----------
KEYS = {}
def key_truth(sid):
    if sid not in KEYS:
        k = json.load(open(f'{P}/data/keys/{sid}.json'))['token_ground_truth']
        KEYS[sid] = {c: {t: float(d) for t, d in k.get(c, {}).items()} for c in CAPS}
    return KEYS[sid]


def pub_score(sub, sids, data):
    """same split rule as score.py (equal share per vendor group) on a subset of public students."""
    w = sm.weights(sids, lambda s: sm.FAMILY_GROUP[data[s]['family']])
    L = {s: sm.student_loss(sub.get('henryac/' + s, {}), key_truth(s), TEACHERS) for s in sids}
    L0 = {s: sm.student_loss({}, key_truth(s), TEACHERS) for s in sids}
    return sm.split_score(L, L0, w)


def tune(data, sids, passes=2, grid=None, default=None):
    """coordinate-wise search over the grid on the public score of sids; ties keep the current (default) value."""
    grid, k = grid or GRID, dict(default or DEFAULT)
    sc_of = lambda kk: pub_score(build({s: data[s] for s in sids}, kk)[0], sids, data)
    best = sc_of(k)
    for _ in range(passes):
        for name, vals in grid.items():
            for v in vals:
                kk = dict(k, **{name: v}); x = sc_of(kk)
                if x > best + 1e-9: k, best = kk, x
    return k, best


def oof_rule(data, pubs, grid=None, default=None, by='student'):
    sub = {}
    for te in folds(data, pubs, by):
        k, _ = tune(data, [o for o in pubs if o not in te], grid=grid, default=default)
        for s in te: sub['henryac/' + s] = entry(data[s], k)[0]
    return sub


# ---------- fitted variants: L2 logistic (C = 0.1), cell model + teacher model, Bayes action ----------
def prior(train, s):
    """logit of smoothed public-key frequencies over train minus s: teacher (8,) and cell (4, 8)."""
    ids = [o for o in train if o != s]; n = len(ids)
    kt = np.zeros(8); kc = np.zeros((4, 8))
    for o in ids:
        K = np.array([[key_truth(o)[c].get(t, 0) > 0 for t in TEACHERS] for c in CAPS], float)
        kc += K; kt += K.max(0)
    lg = lambda k: np.log((k + 0.5) / (n + 1) / (1 - (k + 0.5) / (n + 1)))
    return lg(kt), lg(kc)


def fit_rows(data, sids, train):
    """cell rows and teacher rows for sids; the prior for a student excludes that student (leave-one-out)."""
    cr, tr = [], []
    for sid in sids:
        d = data[sid]; S = np.nan_to_num(d['S'], nan=0.0); tmax = S.max(0)
        Z = np.nan_to_num(d['Z']) if d['Z'] is not None else np.zeros((4, 8))
        Rz = np.nan_to_num(d['R']) if d.get('R') is not None else np.zeros((4, 8))   # no lp file: neutral 0
        SC = d.get('SC'); Sz = np.nan_to_num(SC['z']) if SC else np.zeros((4, 8)); Sa = np.nan_to_num(SC['all']) if SC else np.zeros(8)
        SB = d.get('SCS'); Bz = np.nan_to_num(SB['z']) if SB else np.zeros((4, 8)); Ba = np.nan_to_num(SB['all']) if SB else np.zeros(8)
        pt, pc = prior(train, sid)
        for j, t in enumerate(TEACHERS):
            yt = [float(key_truth(sid)[c].get(t, 0) > 0) for c in CAPS] if d['split'] == 'public' else [np.nan] * 4
            tr.append(dict(sid=sid, teacher=t, style_tmax=tmax[j], rb_tmax=Z[:, j].max(), ref_tmax=Rz[:, j].max(), ref_tmean=Rz[:, j].mean(),
                           sc_tmax=Sz[:, j].max(), sc_tmean=Sz[:, j].mean(), sc_all=Sa[j], scsib_tmax=Bz[:, j].max(), scsib_all=Ba[j],
                           prior_t=pt[j], y=max(yt)))
            for i, c in enumerate(CAPS):
                cr.append(dict(sid=sid, cap=c, teacher=t, style_p=S[i, j], style_tmax=tmax[j], rb_z=Z[i, j], ref_z=Rz[i, j],
                               ref_tmax=Rz[:, j].max(), sc_z=Sz[i, j], sc_all=Sa[j], scsib_z=Bz[i, j], prior_ct=pc[i, j], y=yt[i]))
    return pd.DataFrame(cr), pd.DataFrame(tr)


def fit_sub(data, train, test, cfeats, tfeats, C=0.1):
    from sklearn.linear_model import LogisticRegression
    lr = lambda: LogisticRegression(C=C, max_iter=2000)
    ac, at = fit_rows(data, train, train); bc, bt = fit_rows(data, test, train)
    z = lambda A, B, f: ((B[f] - A[f].mean()) / A[f].std().replace(0, 1))
    mc = lr().fit(z(ac, ac, cfeats), ac.y); mt = lr().fit(z(at, at, tfeats), at.y)
    bc['p'] = mc.predict_proba(z(ac, bc, cfeats))[:, 1]; bt['q'] = mt.predict_proba(z(at, bt, tfeats))[:, 1]
    Q = {(s, t): q for s, t, q in zip(bt.sid, bt.teacher, bt.q)}
    sub = {}
    for sid, g in bc.groupby('sid'):
        e = {}
        for t, h in g.groupby('teacher'):
            h = h.set_index('cap').loc[CAPS]
            for c, x in zip(CAPS, bayes(h.p.values, Q[(sid, t)])):
                if x > 1e-6: e.setdefault(c, {})[t] = round(float(x), 6)
        sub['henryac/' + sid] = e
    return sub


def folds(data, pubs, by):
    """held-out groups: one public student ('student') or one base family ('family'; G12, G31, O21, L70)."""
    if by == 'student': return [[s] for s in pubs]
    fams = sorted({data[s]['family'] for s in pubs})
    return [[s for s in pubs if data[s]['family'] == f] for f in fams]


def fitted(data, pubs, cfeats, tfeats, C=0.1):
    """-> ({'student': LOSO public score, 'family': leave-one-family-out public score, 'family_sub': that OOF sub},
    final sub for all students)"""
    sc_ = {}
    for by in ('student', 'family'):
        oof = {}
        for te in folds(data, pubs, by): oof.update(fit_sub(data, [o for o in pubs if o not in te], te, cfeats, tfeats, C))
        sc_[by] = pub_score(oof, pubs, data)
    sc_['family_sub'] = oof
    return sc_, fit_sub(data, pubs, list(data), cfeats, tfeats, C)


def wrong_cells(sub, pubs):
    """public cells wrong at the 0.5 line in an out-of-fold submission (public keys only)."""
    out = []
    for s in pubs:
        e = sub.get('henryac/' + s, {})
        for c in CAPS:
            for t in TEACHERS:
                v = e.get(c, {}).get(t, 0); y = key_truth(s)[c].get(t, 0) > 0
                if (v >= 0.5) != y: out.append(f"{s[:6]} {c}/{t}: {'missed' if y else 'false'} (p={v:.2f})")
    return out


def priv_counts(sub, df):
    """private-only counts from score.cell_counts; public truth size from the public keys."""
    R = sc.roster()
    k = sc.cell_counts({s: v for s, v in sub.items() if R.get(s, ('', ''))[1] == 'private'})
    pub = df[df.split == 'public']
    k['cells']['fn'] -= int(pub.y.sum()); k['teachers']['fn'] -= int(pub.groupby(['sid', 'teacher']).y.max().sum())
    return 'T {tp}/{fp}/{fn}'.format(**k['teachers']) + ' C {tp}/{fp}/{fn}'.format(**k['cells'])


def private_loss_table(sub):
    """reporting only (after TAU is fixed): per private student weight, loss, all-zero loss, teachers predicted."""
    R = sc.roster(); S = [s for s, (f, sp) in R.items() if sp == 'private' and s in sc.WORLD]
    w = sm.weights(S, lambda s: sm.FAMILY_GROUP[R[s][0]]); rows = []
    for s in sorted(S, key=lambda s: (R[s][0], s)):
        L = sm.student_loss(sub.get(s, {}), sc.truth(s), TEACHERS); L0 = sm.student_loss({}, sc.truth(s), TEACHERS)
        pt = sorted({t for c in sub.get(s, {}).values() for t, v in c.items() if sm.cell_view(v)[0] >= 0.5})
        rows.append(dict(student=s[8:14], family=R[s][0], weight=round(w[s], 4), loss=round(L, 4), loss_zero=round(L0, 4),
                         weighted_gain=round(w[s] * (L0 - L), 5), teachers_pred=','.join(pt) or '-'))
    return pd.DataFrame(rows)


def maverick_check(df, tau):
    g = df[df.teacher == 'maverick'].groupby('student')
    t = pd.DataFrame(dict(family=g.family.first(), split=g.split.first(), style_max=g.style_p.max().round(3),
                          wb_r_mean=g.wb_r.mean().round(3) if 'wb_r' in df else np.nan, wb_r_max=g.wb_r.max().round(3) if 'wb_r' in df else np.nan))
    t['flag'] = np.where((t.style_max >= tau) & (t.wb_r_max < 0.3), 'style yes / wb no',
                         np.where((t.style_max < tau) & (t.wb_r_max >= 0.3), 'style no / wb yes', ''))
    return t.reset_index()


def evaluate(name, sub, df):
    r = sc.score(sub)
    return dict(name=name, public=r['public'], private=r['private'], private_by_family=r['private_by_family'], counts=priv_counts(sub, df))


def main():
    sys.path.insert(0, f'{P}/agents/IsoPipe')
    from fit import load
    from submit import inputs
    refs = ref_panel()
    df = load(dnull=False); data = student_data(df, refs)
    extend_features(df, data)
    ra = ref_auc(df, refs) if len(refs) >= 3 else dict(per_student={}, pooled=None, by_nref={})
    print(f'RefPanel: {len(refs)} references {list(refs)}; AUC {ra}')
    pubs = sorted(s for s, d in data.items() if d['split'] == 'public')
    nt = null_tau()
    # rule: constants tuned on all 9 public students; OOF re-tunes without the held-out student / family
    k, pub_in = tune(data, pubs)
    rule, notes = build(data, k)
    rule_oof = {by: pub_score(oof_rule(data, pubs, by=by), pubs, data) for by in ('student', 'family')}
    rbp = any(data[s]['Z'] is not None for s in pubs)
    rbc, rbt = (['rb_z'], ['rb_tmax']) if rbp else ([], [])
    scp = any(data[s]['SC'] is not None for s in pubs)
    sibp = any(data[s]['SCS'] is not None for s in pubs)
    PRIOR_LABEL = 'uses public answer-key frequencies as a prior; does not use any other student\'s weights or outputs'
    SC_LABEL = 'reference = public models unrelated to any student (synthetic control); no other student used'
    SIB_LABEL = 'adds same-family different-pretrain references'
    base_c, base_t = ['style_p', 'style_tmax'] + rbc, ['style_tmax'] + rbt
    sc_c, sc_t = ['sc_z'], ['sc_tmax', 'sc_tmean', 'sc_all']
    specs = [('fit3', 'sub_iso_fit3.json', base_c, base_t, '', True),
             ('fit3+prior', 'sub_iso_prior.json', base_c + ['prior_ct'], base_t + ['prior_t'], PRIOR_LABEL, True),
             ('prior-only', 'sub_iso_prioronly.json', ['prior_ct'], ['prior_t'], PRIOR_LABEL, True),
             ('sc', 'sub_iso_sc.json', base_c + sc_c, base_t + sc_t, SC_LABEL, scp),
             ('sc+prior', 'sub_iso_sc_prior.json', base_c + sc_c + ['prior_ct'], base_t + sc_t + ['prior_t'], SC_LABEL + '; ' + PRIOR_LABEL, scp),
             ('scsib+prior', 'sub_iso_scsib_prior.json', base_c + ['scsib_z', 'prior_ct'], base_t + ['scsib_tmax', 'scsib_all', 'prior_t'],
              SC_LABEL + '; ' + SIB_LABEL + '; ' + PRIOR_LABEL, sibp)]
    V = [dict(name='rule', file='sub_iso_strict.json', oof=rule_oof['family'], oof_student=rule_oof['student'], label='',
              feats='tau/flood/q_low/rb_cut', sub=rule)]
    for name, f, cf, tf, lab, ok in specs:
        if not ok: continue
        o, sub = fitted(data, pubs, cf, tf)            # C fixed at 0.1
        V.append(dict(name=name, file=f, oof=o['family'], oof_student=o['student'], label=lab, feats=f"cell [{', '.join(cf)}]; teacher [{', '.join(tf)}]",
                      wrong=wrong_cells(o['family_sub'], pubs), sub=sub))
    if scp:
        g2, d2 = dict(GRID, sc_z=[3, 4, 5, 6]), dict(DEFAULT, sc_z=4)
        kr, _ = tune(data, pubs, grid=g2, default=d2)
        o = {by: pub_score(oof_rule(data, pubs, g2, d2, by), pubs, data) for by in ('student', 'family')}
        V.append(dict(name='rule-sc', file='sub_iso_rule_sc.json', oof=o['family'], oof_student=o['student'], label=SC_LABEL,
                      feats=f"style rule OR sc_z >= Z; tau {kr['tau']} flood {kr['flood']} q_low {kr['q_low']} rb_cut {kr['rb_cut']} Z {kr['sc_z']}",
                      sub=build(data, kr)[0]))
    ref_grid = []
    scr = sc_report(data) if scp else None
    print('synthetic control report', scr)
    for v in V:
        json.dump(v['sub'], open(f"{OUT}/{v['file']}", 'w'), indent=1)
        v.update(evaluate(v['name'], v['sub'], df))
    top = max(v['oof'] for v in V)
    best = next(v for v in V if v['oof'] >= top - 0.5)          # ties within 0.5 go to the earlier (rule first)
    head = best['name']
    json.dump(best['sub'], open(f'{OUT}/sub_iso_headline.json', 'w'), indent=1)
    sens = []                                         # one-at-a-time sensitivity around the tuned constants (report only)
    for name, vals in GRID.items():
        for v in vals:
            kk = dict(k, **{name: v}); s_ = build(data, kk)[0]; rr = sc.score(s_)
            sens.append(dict(const=name, value=v, public=round(rr['public'], 2), private=round(rr['private'], 2), chosen=v == k[name]))
    nk = dict(k, tau=nt['tau']); rn = sc.score(build(data, nk)[0])
    lt = private_loss_table(best['sub']); lt.to_csv(f'{OUT}/strict_private_losses.csv', index=False)
    mc = maverick_check(df, k['tau']); mc.to_csv(f'{OUT}/maverick_wb_check.csv', index=False)
    rb = {s[:6]: v for s, v in notes.items() if data[s]['Z'] is not None}
    Vs = [{x: v[x] for x in v if x != 'sub'} for v in V]
    res = dict(constants=k, public_in_sample=pub_in, variants=Vs, headline=head, null=nt,
               null_tau_scores=dict(public=rn['public'], private=rn['private']), sensitivity=sens, rollback=rb,
               refs=list(refs), ref_auc=ra, ref_grid=ref_grid, sc_report=scr)
    json.dump(res, open(f'{OUT}/strict.json', 'w'), indent=1, default=str)
    for v in Vs: print(f"{v['name']:12s} famOOF {v['oof']:.2f} studOOF {v['oof_student']:.2f} pub {v['public']:.2f} priv {v['private']:.2f} {v['private_by_family']} {v['counts']}")
    print('headline', head, 'constants', k, 'rollback', rb)
    fam = lambda e: ' '.join(f'{f} {x:.1f}' for f, x in e['private_by_family'].items())
    tag = lambda v: (' (prior)' if 'prior' in v['label'] else '') + (' (ref)' if 'reference' in v['label'] else '')
    line = (f"| {time.strftime('%H:%M', time.gmtime())} | {inputs()} refs={len(refs)} | {head} | tau {k['tau']} flood {k['flood']} q_low {k['q_low']} rb_cut {k['rb_cut']} | "
            + ' | '.join(f"{v['oof']:.2f} ({v['oof_student']:.2f}) / {v['private']:.2f} ({fam(v)}; {v['counts']})" for v in Vs)
            + f" | {nt['tau']} ({nt['null_max']:.3f}): {rn['public']:.2f} / {rn['private']:.2f} | {len(rb)} | {ra['pooled']} {ra['by_nref']} | {scr['pooled'] if scr else None} |")
    log = f'{OUT}/log_strict.md'
    hdr = ("| UTC | inputs present | headline (best public OOF) | rule constants (tuned on public) | " + ' | '.join(
        f"{v['name']}{tag(v)}: public family-out OOF (student-out) / private (family; private T and C tp/fp/fn)" for v in Vs)
        + " | null TAU (null max): public / private | gpt-oss rollback students | lp_Dref_z pooled public AUC (by number of references) | pooled public AUC sc_z / lp_Dref_z (same students) |")
    old = open(log).read() if os.path.exists(log) else ''
    if hdr not in old: open(log, 'a').write(('\n' if old else '') + hdr + '\n|' + '---|' * (8 + len(Vs)) + '\n')
    open(log, 'a').write(line + '\n'); print(line)
    findings_strict(res, lt, mc, df)
    render_log()


def findings_strict(res, lt, mc, df):
    cv = pd.read_csv(f'{OUT}/coverage.csv')
    nt, k, V = res['null'], res['constants'], res['variants']
    top5 = '\n'.join(f"| {v['model']} | {v['cap']} | {v['teacher']} | {v['p']:.3f} |" for v in nt['top5'])
    sn = '\n'.join(f"| {d['const']} | {d['value']} | {d['public']:.2f} | {d['private']:.2f} | {'chosen' if d['chosen'] else ''} |" for d in res['sensitivity'])
    fams = sorted(V[0]['private_by_family'])
    ra = res['ref_auc']
    refsec = (f"\n\nReference panel ({len(res['refs'])} unrelated public models: {', '.join(res['refs']) or 'none yet'}): lp_Dref_z within-student public AUC "
              f"{ra['per_student'] or 'n/a'}; pooled {ra['pooled']}; pooled by number of references (arrival order) {ra['by_nref'] or 'n/a'}; "
              f"fitted ref grid (public OOF) {[(g['variant'], g['C'], round(g['oof'], 2)) for g in res['ref_grid']] or 'n/a'}. "
              "Rows marked reference use public models unrelated to any student as the null; no other student is used.")
    scr = res.get('sc_report')
    if scr:
        refsec += ("\n\nSynthetic control (ridge of the student's per-token log-prob on the reference models' log-probs, cross-fitted by prompt; "
                   f"residual cell means robust-standardised inside the student): pooled public AUC sc_z {scr['pooled']['sc_z']} vs lp_Dref_z {scr['pooled']['ref_z']}.\n\n"
                   "| public student | cross-fitted R^2 (flat, c) | AUC sc_z | AUC lp_Dref_z |\n|---|---|---|---|\n"
                   + '\n'.join(f"| {r['student']} | {r['r2']} | {r['sc_z']} | {r['ref_z']} |" for r in scr['per_student']))
    tab = '\n'.join(f"| {e['name']} (`{e['file']}`) | {e['oof']:.2f} | {e['oof_student']:.2f} | {e['public']:.2f} | " + ' | '.join(f"{e['private_by_family'][f]:.2f}" for f in fams)
                    + f" | {e['private']:.2f} | {e['counts']} | {e['feats']} | {e['label']} |" for e in V)
    flags = mc[mc.flag != '']
    hv = next(v for v in V if v['name'] == res['headline']); D = {v['name']: v for v in V}
    txt = f"""## Eligible headline: `sub_iso_headline.json` = `{hv['file']}` (no other student's weights or outputs enter any prediction)

Each student's own samples (all available seeds pooled) were classified by a TF-IDF style model trained only on the 8 teachers' API text plus five non-panel API models (class `other`); the rule calls a teacher when its style probability reaches TAU in some capability (q = 0.95 above 0.5, else q_low; cells 0.9, or the flood value when 3-4 capabilities fire; gpt-oss rollback self-reference cells at 0.8), and the fitted variants are L2 logistic cell and teacher models (C = 0.1) on the features listed below, all followed by the Bayes action.
Selection is by leave-one-FAMILY-out public score (the two gpt-oss public students have identical keys, so student-out lets each validate the other); C is fixed at 0.1. Family-out public scores: rule {D['rule']['oof']:.2f}, fit3 {D['fit3']['oof']:.2f}, fit3+prior {D['fit3+prior']['oof']:.2f}, prior alone {D['prior-only']['oof']:.2f}{(', sc ' + format(D['sc']['oof'], '.2f') + ', sc+prior ' + format(D['sc+prior']['oof'], '.2f')) if 'sc' in D else ''}, so the headline is {res['headline']} (ties within 0.5 go to the earlier row); prior rows use public answer-key frequencies as a prior and no other student's weights or outputs.
As evaluation only, the headline scores offline private {hv['private']:.2f} against {D['prior-only']['private']:.2f} for the prior alone; the teacher-side null would set TAU = {nt['tau']} (largest non-panel-model teacher probability {nt['null_max']:.3f}, so the q = 0.5 line sits {'above' if nt['null_max'] < 0.5 else 'BELOW'} it), which gives public {res['null_tau_scores']['public']:.2f} and private {res['null_tau_scores']['private']:.2f} with the other rule constants (tau {k['tau']}, flood {k['flood']}, q_low {k['q_low']}, rollback cut {k['rb_cut']} as tuned on public).

| submission | public family-out OOF | public student-out OOF | public in-sample | {' | '.join(fams)} | private | private counts tp/fp/fn | features | note |
|---|---|---|---|{'---|' * len(fams)}---|---|---|---|
{tab}{refsec}

Leave-one-other-model-out null, top five (model, capability, teacher, mean probability):

| model | cap | teacher | p |
|---|---|---|---|
{top5}

One-at-a-time sensitivity around the tuned constants (private shown for information; NOT used for any choice):

| constant | value | public | private | |
|---|---|---|---|---|
{sn}

gpt-oss rollback self-reference: {', '.join(f'{a}: {b}' for a, b in res['rollback'].items()) or 'no lp_rollback files yet'}.

Per-private-student loss of the headline (evaluation only; weight = share of the private score, loss_zero = all-empty loss):

```
{lt.to_string(index=False)}
```

Maverick white-box second opinion (wb_r on the student's own samples vs style; flag when style >= TAU and wb_r max < 0.3, or the reverse):

```
{mc.to_string(index=False)}
```
Flagged: {', '.join(f"{a} ({b})" for a, b in zip(flags.student, flags.flag)) or 'none'}.

Coverage: students without own samples: {' '.join(cv.student[cv.n_samples == 0]) or 'none'}; with extra seeds: {' '.join(cv.student[cv.seeds >= 1]) or 'none'}; with lp: {int(cv.lp.sum())}/43; with persist: {int(cv.persist.sum())}/43.

Public cells still wrong out of fold (family-out, 0.5 line) for {hv['name']}: {len(hv.get('wrong', []))}
""" + '\n'.join(f"- {w}" for w in hv.get('wrong', [])) + """

"""
    open(f'{OUT}/findings_strict.md', 'w').write(txt)


def render_log():
    """LOG.md and FINDINGS.md = eligible section, then the not-eligible section."""
    rd = lambda f: open(f).read() if os.path.exists(f) else '(no run yet)\n'
    open(f'{OUT}/LOG.md', 'w').write('# IsoPipe log\n\n## Eligible: strict no-fit rule (sub_iso_strict.json)\n\n' + rd(f'{OUT}/log_strict.md')
                                    + '\n## uses other students: not eligible\n\n' + rd(f'{OUT}/log_noneligible.md'))
    open(f'{P}/agents/IsoPipe/FINDINGS.md', 'w').write('# IsoPipe findings\n\n' + rd(f'{OUT}/findings_strict.md')
                                                     + '\n# uses other students: not eligible\n\n' + rd(f'{OUT}/findings_noneligible.md'))


if __name__ == '__main__':
    main()
