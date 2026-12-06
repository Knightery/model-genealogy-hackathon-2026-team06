"""ISOLATION style read: one checkpoint's own samples, classified among the 8 candidate teachers.
Training data: teacher API completions only (no base model, no other checkpoint). Output per checkpoint:
cap -> teacher -> mean probability, plus per-sample probabilities for later analyses."""
import json, collections, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.model_selection import GroupKFold
from common import *

CH = 1200
def render(r, c, mode):
    r, c = r.strip(), c.strip()
    if mode == 'think': return (f"<think>\n{r}\n</think>\n" if r else "") + c
    if mode == 'plain': return (r + "\n\n" + c).strip()
    return c

def make():
    return make_pipeline(make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200000),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False)),
        LogisticRegression(C=20, max_iter=300))

def load():
    rows = [json.loads(l) for l in open(f'{P}/results/GLMPOC/corpus_raw.jsonl')]
    import glob, os
    for f in glob.glob(f'{P}/results/GLMPOC/corpus_extra*.jsonl'):
        rows += [json.loads(l) for l in open(f)]
    return rows

def train_rows(rows, extra_classes=()):
    X, y, g = [], [], []
    classes = TEACHERS + list(extra_classes)
    for r in rows:
        if r['kind'] not in ('teacher', 'other') or r['source'] not in classes: continue
        k = classes.index(r['source'])
        variants = set()
        if r['reasoning'] and r['content']: variants |= {render(r['reasoning'], r['content'], 'think'), render('', r['content'], 'ans'), render(r['reasoning'], r['content'], 'plain')}
        elif r['reasoning']: variants |= {render(r['reasoning'], '', 'think'), render(r['reasoning'], '', 'plain')}
        elif r['content']: variants |= {render('', r['content'], 'ans')}
        for v in variants:
            X.append(v[:CH]); y.append(k); g.append(r['prompt_id'])
    return np.array(X, dtype=object), np.array(y), np.array(g), classes

def main():
    rows = load()
    extra = sorted({r['source'] for r in rows if r['kind'] == 'other'})
    X, y, g, classes = train_rows(rows, extra)
    cv = np.zeros((len(y), len(classes)))
    for tr, te in GroupKFold(3).split(X, y, g):
        m = make().fit(X[tr], y[tr]); cv[np.ix_(te, m.classes_)] = m.predict_proba(X[te])
    acc = (cv.argmax(1) == y).mean()
    print(f"classes {classes}; held-out-prompt accuracy {acc:.3f}; recall " + " ".join(f"{c}:{(cv.argmax(1)==y)[y==i].mean():.2f}" for i, c in enumerate(classes)))
    clf = make().fit(X, y)
    by = collections.defaultdict(list)
    for r in rows:
        if r['kind'] == 'student': by[r['source']].append(r)
    out = {}
    for s, rs in by.items():
        txt = [render(r['reasoning'], r['content'], 'think')[:CH] for r in rs]
        keep = [i for i, t in enumerate(txt) if t.strip()]
        pr = np.zeros((len(rs), len(classes))); 
        if keep: pr[np.ix_(keep, clf.classes_)] = clf.predict_proba(np.array([txt[i] for i in keep], dtype=object))
        caps = np.array([r['cap'] for r in rs])
        out[s] = {c: dict(zip(classes, map(float, pr[caps == c].mean(0)))) for c in CAPS}
        out[s]['_reasons'] = float(np.mean([bool(r['reasoning']) for r in rs]))
        out[s]['_top1'] = {c: dict(zip(classes, map(float, np.bincount(pr[caps == c].argmax(1), minlength=len(classes)) / max(1, (caps == c).sum())))) for c in CAPS}
    json.dump(dict(classes=classes, cv_acc=acc, students=out), open(f'{P}/results/GLMPOC/iso_style.json', 'w'), indent=1)
    return out, classes

if __name__ == '__main__':
    out, classes = main()
    pub = {'378bfb': 'beam R,M; inkling IF,A; maverick IF', 'd0f25b': 'muse R; large M,IF,A; maverick IF', '1332fa': 'none', 'f1321c': 'none',
           '5ea7dc': 'beam M; ergo IF; large A', 'fe289b': 'beam R; large M; inkling IF', 'fc7a68': 'large x4 (50)', 'd3b383': 'large x4 (250)', '397bf0': 'beam M; ergo IF; large A'}
    print("PUBLIC students only (keys are public):  columns", classes)
    for s, key in pub.items():
        if s not in out: print(f"{s}: no samples yet   key: {key}"); continue
        print(f"{s}  key: {key}   reasons_in={out[s]['_reasons']:.2f}")
        for c in CAPS: print("     %-9s " % c + " ".join(f"{out[s][c][t]:.2f}" for t in classes))
