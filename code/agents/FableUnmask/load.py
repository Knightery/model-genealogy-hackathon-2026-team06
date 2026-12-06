"""Character-aligned cumulative log-prob grids for every model (references and students).

For each (model, variant, text): tokens are re-derived with the model's tokenizer to get the character end of
each scored token; cumulative log-prob is interpolated onto a fixed character grid (step STEP chars).
Cache: results/FableUnmask/grid_<variant>.npz  with  texts (ids), grid G[model] (n_text, NG) float32 (nan past
coverage), cover[model] (n_text) chars covered, tlen (n_text) chars of the target.
No keys are read here.
usage: load.py [--refresh]
"""
import gzip, json, os, sys, glob, urllib.request
import numpy as np
from multiprocessing import Pool

P = '/home/ubuntu/studies/weight-genealogy-20261205'
OUT = f'{P}/results/FableUnmask'
STEP, NG = 16, 200          # grid positions k*STEP, k = 0..NG-1  (covers 3184 chars)
CLIP = float(os.environ.get('CLIP', 0))        # floor per-token log-prob at -CLIP nats before summing (0 = off)
GDIR = 'grid' if not CLIP else f'grid_k{CLIP:g}'
FAMTOK = {'G12': '1332fa', 'G31': 'f1321c', 'O21': '9e85d3', 'A9': 'de732c', 'L70': 'llama31_70b'}
SPANS = {'G12': '1332fa', 'G31': 'f1321c', 'O21': '9e85d3', 'A9': 'de732c', 'L70': 'llama31_70b'}


def families():
    F = json.load(open(f'{P}/data/families.json'))
    out = {}
    for fam, v in F.items():
        if isinstance(v, dict) and 'split' in v:
            for sid in v['split']:
                out[sid[:6]] = fam
    out['gptoss20b'] = 'O21'; out['llama31_70b'] = 'L70'
    return out


def corpus(which='raw'):
    rows = {}
    f = f'{P}/results/GLMPOC/corpus_raw.jsonl' if which == 'raw' else f'{P}/results/GLMPOC/corpus_extra_other.jsonl'
    for l in open(f):
        r = json.loads(l)
        if r['kind'] == 'teacher' or which != 'raw':
            rows[r['text_id']] = r
    return rows


def target(r, v):
    """Stripped target text (student convention)."""
    rs, cs = (r.get('reasoning') or ''), (r.get('content') or '')
    if v == 'c':
        return cs.strip()
    return (rs + '\n\n' + cs).strip()


def ref_tok(name):
    d = f'{OUT}/tok/{name}'
    f = f'{d}/tokenizer.json'
    if not os.path.exists(f):
        os.makedirs(d, exist_ok=True)
        if name.startswith('sib_'):
            man = json.load(open(f'{P}/agents/TeacherMav/sibling/manifest.json'))[name[4:]]
        else:
            man = json.load(open(f'{P}/agents/TeacherMav/panel/manifest.json'))[name]
        urllib.request.urlretrieve(f"https://huggingface.co/{man['repo']}/resolve/{man['revision']}/tokenizer.json", f)
    return f


def read_lp(path, variants=('c', 'flat')):
    out = {}
    with gzip.open(path, 'rt') as fh:
        for l in fh:
            j = json.loads(l)
            if j['variant'] in variants:
                a = np.asarray(j['tok_lp'], dtype=np.float64)
                out[(j['text_id'], j['variant'])] = np.maximum(a, -CLIP) if CLIP else a
    return out


def grid_from(ends, lp, tlen):
    """ends: char end of each scored token (monotone), lp per token -> cumulative lp on the grid."""
    n = min(len(ends), len(lp))
    if n == 0:
        return np.full(NG, np.nan, np.float32), 0
    ends = np.maximum.accumulate(np.asarray(ends[:n], dtype=np.float64))
    cum = np.concatenate([[0.0], np.cumsum(lp[:n])])
    xs = np.concatenate([[0.0], ends])
    # make xs strictly usable for interp (zero-length tokens keep their mass at that position)
    cover = xs[-1]
    g = np.arange(NG) * STEP
    val = np.interp(g, xs, cum).astype(np.float32)
    val[g > cover] = np.nan
    return val, cover


def work(job):
    kind, name, lpfile, tokfile, extra = job
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokfile)
    C = corpus(extra.get('corpus', 'raw'))
    lp = read_lp(lpfile)
    res = {}
    bad = 0; tot = 0
    rhos = []
    prefixes = {}
    if kind == 'student' and extra.get('spans'):
        with gzip.open(extra['spans'], 'rt') as fh:
            for l in fh:
                j = json.loads(l)
                if j['variant'] in ('c', 'flat'):
                    prefixes[(j['text_id'], j['variant'])] = (j['prefix'], j['target_ids'])
    for (tid, v), a in lp.items():
        if tid not in C:
            continue
        r = C[tid]
        txt = target(r, v)
        tot += 1
        if kind == 'ref':
            raw = (r['content'] if v == 'c' else txt)
            lead = len(raw) - len(raw.lstrip()) if v == 'c' else 0
            e = tok.encode(raw, add_special_tokens=False)
            full = [max(0, o[1] - lead) for o in e.offsets]
            if abs(min(512, len(full)) - len(a)) <= 2:
                ends = full[:512]
            else:
                # tokenizer.json does not reproduce the scorer's tokenization (OLMo): map token index
                # proportionally; for truncated texts use the ratio seen on untruncated ones.
                bad += 1
                if len(a) < 512:
                    rho = len(full) / len(a); rhos.append(rho)
                else:
                    rho = float(np.median(rhos)) if rhos else 0.9
                ends = np.interp(np.arange(1, len(a) + 1) * rho, np.arange(1, len(full) + 1), full)
        else:
            if (tid, v) in prefixes:
                pre, tids = prefixes[(tid, v)]
                e = tok.encode(pre + txt, add_special_tokens=False)
                k0 = next((i for i, o in enumerate(e.offsets) if o[0] >= len(pre)), len(e.offsets))
                ids = e.ids[k0:k0 + 512]
                ends = [o[1] - len(pre) for o in e.offsets[k0:k0 + 512]]
                if ids != tids[:len(ids)] or len(ids) != len(a):
                    bad += 1
            else:
                e = tok.encode(txt, add_special_tokens=False)
                ends = [o[1] for o in e.offsets[:512]]
                if len(ends) != len(a):
                    bad += 1
        g, cover = grid_from(ends, a, len(txt))
        res[(tid, v)] = (g, cover, len(txt))
    return name, res, bad, tot


def jobs(which='raw'):
    fam = families()
    J = []
    pre = 'lp_' if which == 'raw' else 'lpo_'
    for f in sorted(glob.glob(f'{P}/results/RefPanel/{pre}*.jsonl.gz')):
        name = os.path.basename(f)[len(pre):-9]
        J.append(('ref', 'ref:' + name, f, ref_tok(name), {'corpus': which}))
    for f in sorted(glob.glob(f'{P}/results/FwdGain/{pre}*.jsonl.gz')):
        name = os.path.basename(f)[len(pre):-9]
        fm = fam.get(name)
        if fm is None:
            continue
        ex = {'corpus': which}
        if which == 'raw':
            ex['spans'] = f'{P}/results/FwdGain/spans_{SPANS[fm]}.jsonl.gz'
            if not os.path.exists(ex['spans']):
                ex.pop('spans')
        J.append(('student', name, f, f'{P}/results/FwdGain/tok/{FAMTOK[fm]}/tokenizer.json', ex))
    return J


def build(which='raw', only_new=True):
    tag = '' if which == 'raw' else 'o_'
    C = corpus(which)
    J = jobs(which)
    for v in ('flat', 'c'):
        os.makedirs(f'{OUT}/{GDIR}', exist_ok=True)
    todo = [j for j in J if not (only_new and os.path.exists(f"{OUT}/{GDIR}/{tag}{j[1].replace(':', '_')}.npz")
                                 and os.path.getmtime(f"{OUT}/{GDIR}/{tag}{j[1].replace(':', '_')}.npz") > os.path.getmtime(j[2]))]
    if not todo:
        return
    with Pool(min(8, len(todo))) as pool:
        for name, res, bad, tot in pool.imap_unordered(work, todo):
            tids = sorted(C)
            out = {}
            for v in ('flat', 'c'):
                G = np.full((len(tids), NG), np.nan, np.float32); cov = np.zeros(len(tids)); tl = np.zeros(len(tids))
                for i, t in enumerate(tids):
                    if (t, v) in res:
                        G[i], cov[i], tl[i] = res[(t, v)]
                out[f'G_{v}'] = G; out[f'cov_{v}'] = cov; out[f'tlen_{v}'] = tl
            np.savez_compressed(f"{OUT}/{GDIR}/{tag}{name.replace(':', '_')}.npz", tids=np.array(tids), **out)
            print(f'{name}: {tot} rows, token-count mismatches {bad}', flush=True)


if __name__ == '__main__':
    build('raw', only_new='--refresh' not in sys.argv)
    if glob.glob(f'{P}/results/RefPanel/lpo_*.jsonl.gz') or glob.glob(f'{P}/results/FwdGain/lpo_*.jsonl.gz'):
        build('other', only_new='--refresh' not in sys.argv)
