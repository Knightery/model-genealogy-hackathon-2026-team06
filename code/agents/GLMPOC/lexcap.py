"""Key-free capability read of a stage from the vocabulary rows it moved.
Reference: our own capability-labelled text (benchmark prompts + teacher API completions), tokenised with the
family tokenizer. Signature of capability c = top-K tokens by log-odds (c vs the other three), min count 5.
Stage score for c = mean within-stage percentile of row movement over the signature, minus the same for
frequency-matched random rows (z over 200 draws). No answer keys."""
import json, glob, sys, collections
import numpy as np
from tokenizers import Tokenizer
from common import *

TOK = {'G12': 'gemma12', 'G31': 'gemma12', 'O21': 'o21', 'L70': 'l70', 'A9': 'a9'}

def ref_counts(fam):
    tok = Tokenizer.from_file(f'{P}/data/tokenizer_{TOK[fam]}.json')
    V = tok.get_vocab_size(with_added_tokens=True)
    cnt = {c: np.zeros(V) for c in CAPS}
    rows = [json.loads(l) for l in open(f'{P}/results/GLMPOC/corpus_raw.jsonl')]
    seen = set()
    for r in rows:
        if r['kind'] != 'teacher': continue
        texts = [r['reasoning'], r['content']]
        if r['prompt_id'] not in seen:
            seen.add(r['prompt_id']); texts.append(r['user'])
        for t in texts:
            if t:
                ids = tok.encode(t, add_special_tokens=False).ids
                np.add.at(cnt[r['cap']], ids, 1)
    return cnt

def signatures(cnt, K=1000, minc=5):
    tot = sum(cnt.values()); sig = {}
    for c in CAPS:
        a = cnt[c]; b = tot - a; A, B = a.sum(), b.sum(); pr = 0.01 * tot / tot.sum() * 1000 + 1e-3
        lo = np.log((a + pr) / (A - a + pr.sum())) - np.log((b + pr) / (B - b + pr.sum()))
        z = lo / np.sqrt(1 / (a + pr) + 1 / (b + pr))
        z[a < minc] = -np.inf
        sig[c] = np.argsort(-z)[:K]
    return sig, tot

def stage_arrays(fam):
    """-> {(parent6, child6): row movement vector (nch, l2)} for the input embedding."""
    out = {}
    if fam in ('G12', 'G31'):
        z = np.load(f'{P}/results/Main/stage_rows.npz')
        for i, s in enumerate(z['stages']):
            f, e = s.split(':'); 
            if f == fam:
                p, c = e.split('>'); out[(p, c)] = (z['nch'][i], z['l2'][i])
    else:
        for fn in ('small_rows', 'base_rows'):
            z = np.load(f'{P}/results/Main/{fn}.npz')
            for k in z.keys():
                f, io, e, kind = k.split(':')
                if f == fam and io == 'in' and kind == 'nch':
                    p, c = e.split('>'); p = {'base': {'O21': 'gptoss20b', 'L70': 'llama31_70b'}.get(fam, p)}.get(p, p)
                    out[(p, c)] = (z[k], z[k[:-3] + 'l2'])
    return out

def read(fam, K=1000, kind='l2', seed=0):
    cnt = ref_counts(fam); sig, tot = signatures(cnt, K)
    arr = stage_arrays(fam); rng = np.random.default_rng(seed)
    V = len(tot); freq_bin = np.digitize(np.log1p(tot), np.quantile(np.log1p(tot[tot > 0]), np.linspace(0, 1, 11)[1:-1]))
    pool = {b: np.where((freq_bin == b) & (tot > 0))[0] for b in range(10)}
    res = {}
    for e, (nch, l2) in arr.items():
        x = (nch if kind == 'nch' else l2).astype(float)[:V]
        pct = np.argsort(np.argsort(x)) / len(x)
        zs = {}
        for c in CAPS:
            s = sig[c]; obs = pct[s].mean()
            null = [np.mean([pct[rng.choice(pool[b])] for b in freq_bin[s]]) for _ in range(60)]
            zs[c] = (obs - np.mean(null)) / (np.std(null) + 1e-9)
        res[e] = zs
    return res

if __name__ == '__main__':
    T = truth_stages(); out = {}
    for kind in ('l2', 'nch'):
        hit = n = 0
        for fam in ('O21', 'L70', 'A9', 'G12', 'G31'):
            r = read(fam, kind=kind)
            for (p, c), zs in r.items():
                tr = T.get((p, c))
                if tr is None: continue
                top = max(zs, key=zs.get); caps = sorted({x[1] for x in tr})
                single = len(caps) == 1
                if single: n += 1; hit += top == caps[0]
                print(f"{kind} {fam} {p}>{c}  " + " ".join(f"{k[:4]}{v:+6.1f}" for k, v in zs.items()) + f"  top={top:9s} truth={'/'.join(caps)} {'OK' if single and top==caps[0] else ('' if not single else 'MISS')}")
                out[f'{kind}|{p}>{c}'] = zs
        print(f"== {kind}: single-capability stages argmax right {hit} of {n}")
    json.dump(out, open(f'{P}/results/GLMPOC/lexcap.json', 'w'), indent=1)
