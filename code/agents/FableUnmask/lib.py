"""Shared data assembly for FableUnmask: character-aligned per-text values for one student and the reference panel."""
import json, glob, os
import numpy as np

P = '/home/ubuntu/studies/weight-genealogy-20261205'
OUT = f'{P}/results/FableUnmask'
TEACHERS = ['large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron']
CAPS = ['reasoning', 'math', 'IF', 'agentic']
STEP = 16
PUBLIC = ['378bfb', 'd0f25b', '1332fa', 'fc7a68', 'd3b383', 'f1321c', '5ea7dc', '397bf0', 'fe289b']
HIDDEN = {'378bfb': [('beam', 'reasoning'), ('beam', 'math'), ('inkling', 'IF'), ('inkling', 'agentic')],
          'd0f25b': [('muse', 'reasoning'), ('large', 'math'), ('large', 'IF'), ('large', 'agentic')],
          '5ea7dc': [('beam', 'math'), ('ergo', 'IF')], '397bf0': [('beam', 'math'), ('ergo', 'IF')],
          'fe289b': [('large', 'math'), ('inkling', 'IF')]}
FAMREP = ['1332fa', 'f1321c', '9e85d3', 'de732c', 'fe289b']   # one checkpoint per student tokenizer (coverage only)


def key(sid6):
    """4x8 0/1 array [cap, teacher] for a PUBLIC student (development only)."""
    f = glob.glob(f'{P}/data/keys/{sid6}*.json')
    if not f:
        return None
    k = json.load(open(f[0]))['ground_truth']
    return np.array([[k[c].get(t, 0) for t in TEACHERS] for c in CAPS], float)


def refs(tag='', sib=False, gdir='grid'):
    """panel reference names; sib=False drops the same-family sibling models (reported separately)."""
    r = sorted(os.path.basename(f)[len(tag) + 4:-4] for f in glob.glob(f'{OUT}/{gdir}/{tag}ref_*.npz'))
    return [x for x in r if sib or not x.startswith('sib_')]


_cache = {}


def grid(name, variant, tag='', gdir='grid'):
    """variant 'rc' = student scored with the reasoning in its own reasoning channel, mapped onto the flat
    character axis; references (and students without a reasoning channel, and texts without reasoning) use flat."""
    k = (name, variant, tag, gdir)
    if k not in _cache:
        v = 'flat' if variant == 'rc' else variant
        z = np.load(f"{OUT}/{gdir}/{tag}{name}.npz")
        G, cov = z[f'G_{v}'].astype(np.float64), z[f'cov_{v}'].copy()
        f = f"{OUT}/{gdir}/rc_{name}.npz"
        if variant == 'rc' and not tag and os.path.exists(f):
            r = np.load(f)
            has = r['cov_rc'] > 0
            G[has] = r['G_rc'][has]; cov[has] = r['cov_rc'][has]
        _cache[k] = (z['tids'], G, cov, z[f'tlen_{v}'])
    return _cache[k]


class Data:
    """variant 'flat' or 'c'.  which: '' teacher texts, 'o_' the five outside sources (placebo)."""

    def __init__(self, variant='flat', tag='', ref_names=None, clip=0):
        self.variant, self.tag = variant, tag
        self.gdir = gdir = 'grid' if not clip else f'grid_k{clip:g}'
        self.refs = ref_names or refs(tag, gdir=gdir)
        t0 = grid('ref_' + self.refs[0], variant, tag, gdir)
        self.tids = t0[0]
        self.tlen = t0[3]
        cov = np.min([grid('ref_' + r, variant, tag, gdir)[2] for r in sorted(set(self.refs) | set(refs(tag, gdir=gdir)))], axis=0)
        for s in FAMREP:
            if os.path.exists(f'{OUT}/{gdir}/{tag}{s}.npz'):
                cov = np.minimum(cov, grid(s, variant, tag, gdir)[2])
        self.cov = cov                                  # chars covered by every tokenizer
        self.ok = cov >= 32
        sp = [t.split(':') for t in self.tids]
        self.src = np.array([x[1] for x in sp])
        self.prompt = np.array([x[2] for x in sp])
        self.cap = np.array([x[2].split('-')[0] for x in sp])
        self.ncell = None

    def span(self, name, a=0, b=None, per_char=True):
        """log-prob of chars [a, min(b, cov)) per text for model `name` ('ref_x' or student id6)."""
        G = grid(name, self.variant, self.tag, self.gdir)[1]
        n = len(self.tids)
        hi = self.cov if b is None else np.minimum(self.cov, b)
        lo = np.minimum(a, hi)
        def at(x):
            k = x / STEP
            k0 = np.clip(np.floor(k).astype(int), 0, G.shape[1] - 1); k1 = np.clip(k0 + 1, 0, G.shape[1] - 1)
            w = k - k0
            g0 = G[np.arange(n), k0]; g1 = G[np.arange(n), k1]
            g1 = np.where(np.isnan(g1), g0, g1)
            return g0 + w * (g1 - g0)
        v = at(hi) - at(lo)
        ln = hi - lo
        out = np.where(ln >= 16, v / np.maximum(ln, 1) if per_char else v, np.nan)
        return out, ln

    def X(self, a=0, b=None):
        return np.stack([self.span('ref_' + r, a, b)[0] for r in self.refs], 1)


def cell_index(src, cap, sources=TEACHERS):
    """index 0..(4*len(sources)-1) = cap*len + source, -1 if not in list."""
    si = {t: i for i, t in enumerate(sources)}; ci = {c: i for i, c in enumerate(CAPS)}
    return np.array([ci[c] * len(sources) + si[s] if s in si and c in ci else -1 for s, c in zip(src, cap)])


def cell_mean(v, cidx, ncell):
    out = np.full(ncell, np.nan); 
    for k in range(ncell):
        m = (cidx == k) & np.isfinite(v)
        if m.any():
            out[k] = v[m].mean()
    return out


def auc(score, lab):
    from scipy.stats import rankdata
    s, l = np.asarray(score).ravel(), np.asarray(lab).ravel() > 0
    ok = np.isfinite(s); s, l = s[ok], l[ok]
    if l.sum() == 0 or (~l).sum() == 0:
        return np.nan
    r = rankdata(s)
    return (r[l].sum() - l.sum() * (l.sum() + 1) / 2) / (l.sum() * (~l).sum())


def ranks(tab, cells):
    """rank (1 = largest) of each (teacher, cap) cell in a 4x8 table."""
    flat = np.where(np.isfinite(tab), tab, -np.inf).ravel()
    order = (-flat).argsort(); rk = np.empty(32, int); rk[order] = np.arange(1, 33)
    return [int(rk[CAPS.index(c) * 8 + TEACHERS.index(t)]) for t, c in cells]


def show(tab, k=None, fmt='{:6.2f}'):
    s = '          ' + ' '.join(f'{t[:7]:>7}' for t in TEACHERS) + '\n'
    for i, c in enumerate(CAPS):
        s += f'{c[:9]:9} ' + ' '.join((fmt.format(tab[i, j]) + ('*' if k is not None and k[i, j] else ' ')) for j in range(8)) + '\n'
    return s
