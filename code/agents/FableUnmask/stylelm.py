"""Cross-fitted n-gram style likelihoods: for every text (teacher and placebo) and every source s (8 teachers + 5
outside models), the per-token log-likelihood ratio of the scored span under a bigram model of s's OTHER-prompt
texts versus a pooled bigram model.  Text only; no student, no key.
Cache: results/FableUnmask/stylelm_<variant>.npz  (tids_t, L_t [n_t, 13], tids_o, L_o [n_o, 13], sources)."""
import re, math, numpy as np, load, lib
from collections import Counter, defaultdict
TOKRE = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|\d+|\n+|[^\sA-Za-z\d]")
OTH = ['o_dsflash', 'o_haiku', 'o_hydrogen', 'o_kimi', 'o_luna']
SOURCES = lib.TEACHERS + OTH
NF = 5

def toks(s):
    out = ['<s>']
    for t in TOKRE.findall(s):
        if t[0].isdigit(): out.append('<n>')
        elif t[0] == '\n': out.append('<nl2>' if len(t) > 1 else '<nl>')
        else: out.append(t.lower())
    return out

class LM:
    def __init__(self): self.u = Counter(); self.b = defaultdict(Counter); self.n = 0
    def add(self, w):
        self.u.update(w[1:]); self.n += len(w) - 1
        for a, c in zip(w[:-1], w[1:]): self.b[a][c] += 1

def score(w, lm, pool, V, d=0.75, k=0.5):
    """interpolated absolute-discount bigram of the source, backing off to its unigram, then the pooled unigram."""
    tot = 0.0
    for a, c in zip(w[:-1], w[1:]):
        pu_pool = (pool.u.get(c, 0) + 0.1) / (pool.n + 0.1 * V)
        pu = (lm.u.get(c, 0) + k * 200 * pu_pool) / (lm.n + k * 200)
        ba = lm.b.get(a)
        if ba:
            na = sum(ba.values()); p = max(ba.get(c, 0) - d, 0) / na + d * len(ba) / na * pu
        else:
            p = pu
        tot += math.log(p)
    return tot / max(len(w) - 1, 1)

def build(variant='flat'):
    D = lib.Data(variant); Do = lib.Data(variant, 'o_')
    Ct, Co = load.corpus('raw'), load.corpus('other')
    v = 'flat' if variant == 'rc' else variant
    items = [(tid, D.src[i], D.prompt[i], toks(load.target(Ct[tid], v)[:max(int(D.cov[i]), 1)])) for i, tid in enumerate(D.tids)]
    items += [(tid, Do.src[i], Do.prompt[i], toks(load.target(Co[tid], v)[:max(int(Do.cov[i]), 1)])) for i, tid in enumerate(Do.tids)]
    prompts = sorted({p for _, _, p, _ in items}); rng = np.random.RandomState(0)
    fold = dict(zip(prompts, rng.permutation(len(prompts)) % NF))
    V = len({w for it in items for w in it[3]})
    L = np.zeros((len(items), len(SOURCES)))
    for f in range(NF):
        lms = {s: LM() for s in SOURCES}; pool = LM()
        for tid, s, p, w in items:
            if fold[p] != f and len(w) > 1:
                lms[s].add(w); pool.add(w)
        for i, (tid, s, p, w) in enumerate(items):
            if fold[p] == f:
                base = score(w, pool, pool, V)
                L[i] = [score(w, lms[q], pool, V) - base for q in SOURCES]
    nt = len(D.tids)
    np.savez_compressed(f'{lib.OUT}/stylelm_{variant}.npz', tids_t=D.tids, L_t=L[:nt], tids_o=Do.tids, L_o=L[nt:], sources=np.array(SOURCES))
    return L[:nt], L[nt:]

if __name__ == '__main__':
    Lt, Lo = build('flat')
    D = lib.Data('flat'); Do = lib.Data('flat', 'o_')
    np.set_printoptions(linewidth=220, precision=2, suppress=True)
    print('mean LLR (rows = text source, cols = LM source)', [s[:5] for s in SOURCES])
    for s in lib.TEACHERS: print(f'{s[:8]:9}', Lt[D.src == s].mean(0))
    for s in OTH: print(f'{s[:8]:9}', Lo[Do.src == s].mean(0))
    acc = (Lt.argmax(1) == np.array([SOURCES.index(s) for s in D.src])).mean()
    print('argmax accuracy on teacher texts', acc)
