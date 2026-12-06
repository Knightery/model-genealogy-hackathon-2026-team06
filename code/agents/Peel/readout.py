"""Style-classifier readout of Peel sample files (this box, CPU).
usage: readout.py ID6 ...  -> results/Peel/peel_<id6>.json
Levels: s1 (existing IsoProbe unpeeled sample, vLLM, max_new 384), A0 (our HF unpeeled, max_new 256), A<a>, B<rise>.
Per level: {cap: {class: mean prob}}, {cap+'_renorm': mean probs renormalised over the 7 teachers other than maverick},
n, mean_chars, mean_tok, degenerate fraction (see degenerate())."""
import glob, json, os, pickle, sys, warnings, zlib
warnings.filterwarnings('ignore')
import numpy as np
P = '/home/ubuntu/studies/weight-genealogy-20261205'
sys.path.insert(0, f'{P}/agents/IsoPipe'); sys.path.insert(0, f'{P}/agents/GLMPOC'); sys.path.insert(1, f'{P}/agents/FuncGrad')
import features as F
from iso_style import render, CH
CAPS = ('reasoning', 'math', 'IF', 'agentic')
clf, classes = pickle.load(open(f'{P}/results/FableCap/style_clf.pkl', 'rb'))
REN = [c for c in classes if c not in ('maverick', 'other')]


def degenerate(rc):
    """empty, one token repeated, highly repetitive (zlib ratio < 0.15 on >= 400 bytes), or word salad
    (> 30% of words contain non-Latin letters; all 240 prompts are English)."""
    t = (rc[0] + rc[1]).strip()
    if not t:
        return True
    w = t.split()
    if len(w) >= 8 and len(set(w)) <= 2:
        return True
    tail = w[-40:]
    if len(tail) >= 20 and len(set(tail)) <= 3:
        return True
    b = t.encode()
    if len(b) >= 400 and len(zlib.compress(b)) / len(b) < 0.15:
        return True
    return len(w) >= 20 and np.mean([any(ord(ch) > 0x24F and ch.isalpha() for ch in x) for x in w]) > 0.3


def read(f):
    raw = json.load(open(f)); g = F.gen_rows(f)
    txt = [render(r['reasoning'] or '', r['content'] or '', 'think')[:CH] for r in g]
    keep = [i for i, t in enumerate(txt) if t.strip()]
    pr = np.zeros((len(g), len(classes)))
    if keep:
        pr[np.ix_(keep, clf.classes_)] = clf.predict_proba(np.array([txt[i] for i in keep], dtype=object))
    deg = [degenerate((r['reasoning'] or '', r['content'] or '')) for r in g]
    res = {}
    ks = set(keep)
    ri = [classes.index(c) for c in REN]
    for c in CAPS:
        ix = [i for i, r in enumerate(g) if r['cap'] == c and i in ks]
        if not ix:
            continue
        m = pr[ix].mean(0)
        res[c] = {k: round(float(m[j]), 4) for j, k in enumerate(classes)}
        res[c + '_renorm'] = {k: round(float(m[j] / m[ri].sum()), 4) for j, k in zip(ri, REN)}
    res['n'] = len(g)
    res['mean_chars'] = round(float(np.mean([len(o['text']) for o in raw])), 1)
    res['mean_tok'] = round(float(np.mean([o.get('n_tok', 0) for o in raw])), 1)
    res['degenerate'] = round(float(np.mean(deg)), 4)
    return res


def key(lv):
    if lv == 's1':
        return (0, 0)
    return (1 if lv[0] == 'A' else 2, float(lv[1:]))


def main(id6):
    out = {}
    s1 = f'{P}/results/IsoProbe/gen_{id6}_s1.json'
    if os.path.exists(s1):
        out['s1'] = read(s1)
    for f in glob.glob(f'{P}/results/Peel/samples_{id6}_*.json'):
        out[f.rsplit('_', 1)[1][:-5]] = read(f)
    out = dict(sorted(out.items(), key=lambda x: key(x[0])))
    json.dump(out, open(f'{P}/results/Peel/peel_{id6}.json', 'w'), indent=1)
    for lv, r in out.items():
        print(f'== {id6} {lv} n={r["n"]} chars={r["mean_chars"]} tok={r["mean_tok"]} degen={r["degenerate"]}')
        for c in CAPS:
            top = sorted(r[c].items(), key=lambda x: -x[1])[:3]
            ren = sorted(r[c + '_renorm'].items(), key=lambda x: -x[1])[:3]
            print(f'   {c:9s} ' + '  '.join(f'{k}={v:.2f}' for k, v in top) + '   | renorm: ' + '  '.join(f'{k}={v:.2f}' for k, v in ren))


if __name__ == '__main__':
    for a in sys.argv[1:]:
        main(a)
