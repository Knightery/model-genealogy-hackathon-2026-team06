"""One public checkpoint in, teacher scores out. No weights, keys or other checkpoints opened.

.venv/bin/python agents/ThinkFunc/forward_read.py 378bfb
Output likelihood_<id>.json. Means, fixed effects, prompt-bootstrap intervals and coverage.
"""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from span_read import tag_for,spans,check_span

HERE = Path(__file__).resolve().parent
P = HERE.parents[1]
CAPS = ['reasoning', 'math', 'IF', 'agentic']
TEACHERS = ['large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron']
TOK = {'gemma': 'gemma12', 'harmony': 'o21', 'llama': 'l70'}
PUBLIC = ['378bfb', 'd0f25b', '1332fa', 'f1321c', '5ea7dc', '397bf0', 'fe289b', 'fc7a68', 'd3b383']


def js(a):
    a = np.asarray(a)
    return np.where(np.isfinite(a), a.round(6), None).tolist()


def corpus():
    with (P/'results/GLMPOC/corpus_raw.jsonl').open() as f:
        return {x['text_id']: x for line in f if (x := json.loads(line))['kind'] == 'teacher'}


def token_sites(rows, meta, side):
    """Teacher-only smoothed log relative frequency, out-of-prompt, within capability.
    No student score or key is available when picking sites. Count first 512 target tokens.
    """
    tok = Tokenizer.from_file(str(P/'results/FwdGain/tok'/tag_for(meta['model'],meta['family'])/'tokenizer.json'))
    ids = {}
    vocab = tok.get_vocab_size(); folds = 3
    grouped = defaultdict(list)
    for k, r in rows.items():
        target=side.get((k,'flat'))
        if not target or target['straddle']:continue
        ids[k]=np.array(target['target_ids'])
        # Interleave prompts *within each named dataset*; split a whole prompt for all teachers.
        f = int(r['prompt_id'].rsplit('-', 1)[1]) % folds
        grouped[r['cap']].append((k, TEACHERS.index(r['source']), f))
    diag = {}
    for batch in grouped.values():
        for fold in range(folds):
            cnt = np.zeros((len(TEACHERS), vocab), dtype=np.int32)
            for k, t, f in batch:
                if f != fold: np.add.at(cnt[t], ids[k][12:], 1)
            pool = cnt.sum(0)
            sums=cnt.sum(1); allcount=pool.sum()
            freq = (pool+0.25)/(pool.sum()+vocab*0.25)
            for k, t, f in batch:
                if f != fold: continue
                # Shrink each source's token frequencies (and the other seven pooled) to the panel.
                u = ids[k]; total = sums[t]; rest = allcount-total
                q = (cnt[t,u]+512*freq[u])/(total+512)
                other = (pool[u]-cnt[t,u]+512*freq[u])/(rest+512)
                diag[k] = np.log(q/other), np.log(freq[u])
    return diag


def signature(lp, weights):
    """Within each position band, high teacher-predictive vs other tokens.
    Subtract pooled unigram log frequency before contrasting to roughly match lexical rarity.
    """
    if weights is None or len(lp) != len(weights[0]): return None
    d, logfreq = weights
    diffs = []
    for lo, hi in [(12,32), (32,64), (64,128), (128,256), (256,512)]:
        a = d[lo:hi]; b = (lp[lo:hi] - logfreq[lo:hi]); n = len(a)
        if n < 8: continue
        # Exclude ties at the cutoff completely from the high group. No student's lp chooses sites.
        high = a > np.quantile(a, .75)
        if high.sum() and (~high).sum(): diffs.append(b[high].mean()-b[~high].mean())
    return float(np.mean(diffs)) if diffs else None


def effects(x):
    """OLS of observed entries L_xt on prompt intercepts + teacher effects, sum(theta)=0.
    Residualizes in the actual, possibly unbalanced connected assignment within capability.
    x shape (...,prompt,teacher); stack bootstrap replicates for 8x8 systems. Singleton
    prompts contribute no contrast. Omitted teachers (native-reasoning panel) are removed upstream.
    """
    obs = np.isfinite(x).astype(float); x = np.nan_to_num(x)
    n = obs.sum(-1, keepdims=True).clip(1)
    cross = np.einsum('...pt,...pu->...tu', obs/n, obs)
    m = obs.sum(-2)
    L = m[..., :, None] * np.eye(x.shape[-1]) - cross
    rhs = (x - obs*(x.sum(-1, keepdims=True)/n)).sum(-2)
    # Add the centring constraint; do not return arbitrary pseudoinverse contrasts on disconnected draws.
    ok = np.linalg.matrix_rank(L) == x.shape[-1]-1
    M = L + np.ones_like(L)/x.shape[-1]
    M = np.where(ok[..., None, None], M, np.eye(x.shape[-1]))
    ans = np.linalg.solve(M, rhs[..., None])[..., 0]
    return np.where(ok[..., None], ans, np.nan)


def summarize(rows, scores, boot):
    pids = {c: sorted({r['prompt_id'] for r in rows.values() if r['cap']==c}) for c in CAPS}
    # Exclude structurally unsupported teachers (e.g. no native thought channel), and never
    # silently add a teacher that lacks an entire capability. Keep all raw coverage separately.
    xs, counts = [], []
    for c in CAPS:
        x = np.array([[scores.get('T:'+t+':'+p, np.nan) for t in TEACHERS] for p in pids[c]])
        xs.append(x); counts.append(np.isfinite(x).sum(0))
    active = np.all(np.array(counts)>=2, axis=0)
    out = {'teachers': [t for t, a in zip(TEACHERS,active) if a], 'n_all_teachers': np.array(counts).tolist()}
    if active.sum() < 2: return out
    agg = np.stack([np.nanmean(x[:,active],axis=0) for x in xs]); th = np.stack([effects(x[:,active]) for x in xs]);
    D = th - th.mean(0)
    # Stratified cluster bootstrap: same prompt indices for all teacher columns within task.
    rng = np.random.default_rng(18763)
    draws = []
    for c, x in zip(CAPS,xs):
        ds = np.array([p.rsplit('-',1)[0] for p in pids[c]])
        ix = np.concatenate([rng.choice(np.flatnonzero(ds==v), (boot,(ds==v).sum())) for v in np.unique(ds)], axis=1)
        draws.append(effects(x[:,active][ix]))
    draws = np.stack(draws, axis=1); b = draws-draws.mean(1,keepdims=True)
    winners = np.zeros_like(D)
    for i in range(len(CAPS)):
        ok = np.isfinite(b[:,i]).all(-1)
        winners[i] = (np.bincount(b[ok,i].argmax(1),minlength=D.shape[-1])/ok.sum() if ok.any() else np.nan)
    out.update(raw=js(agg), adjusted=js(th), interaction=js(D), global_relative=js(th.mean(0)),
               interaction_ci=js(np.nanquantile(b,[.025,.975],axis=0)), boot_top_fraction=js(winners),
               boot_connected=int(np.isfinite(b).all((1,2)).sum()), complete_blocks=[int(np.isfinite(x[:,active]).all(1).sum()) for x in xs])
    return out


def run(s, boot):
    f = P/f'results/FwdGain/lp_{s}.jsonl.gz'; meta = json.loads(f.with_name(f'lp_{s}.meta.json').read_text())
    if meta['model'] != s: raise ValueError((s,meta['model']))
    rows = corpus(); side=spans(s,meta['family']); weights=token_sites(rows,meta,side); vals=defaultdict(dict); n=Counter(); seen=set()
    with gzip.open(f, 'rt') as inp:
        for line in inp:
            r = json.loads(line); k, v = r['text_id'], r['variant']
            if k not in rows: continue
            if (k,v) in seen: raise ValueError(('duplicate',k,v))
            check_span(side[k,v],r)
            seen.add((k,v)); lp = np.array(r['tok_lp']); a=r['n_a']
            if len(lp) != a+r['n_b'] or not np.isfinite(lp).all(): raise ValueError(('invalid target',k,v))
            if v=='flat':
                n['flat']+=1
                if len(lp): vals['flat_full'][k]=lp.mean()
                if len(lp)>12: vals['flat_after12'][k]=lp[12:].mean()
                if len(lp)>0: vals['flat_first12'][k]=lp[:12].mean()
                if k in weights and len(weights[k][0])==len(lp): n['lex_length_and_boundary_match']+=1
                d=signature(lp, weights.get(k))
                if d is not None: vals['lexical_sites'][k]=d
            elif v=='c' and len(lp): vals['answer'][k]=lp.mean()
            elif v=='rc':
                g=lp[r['n_open']:a-r['n_close']]
                if len(g)>12: vals['native_reason_after12'][k]=g[12:].mean()
    result={'student':s,'family_template':meta['family'],'caps':CAPS,'candidate_order':TEACHERS,'source':str(f.relative_to(P)),
            'bootstrap_prompt_draws':boot,'quality':dict(n),'stats':{k:summarize(rows,v,boot) for k,v in vals.items()}}
    dest=HERE/f'likelihood_{s}.json'; tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n'); tmp.replace(dest)
    print(s,dict(n),{c:TEACHERS[int(np.argmax(z))] for c,z in zip(CAPS,result['stats']['flat_after12']['interaction'])},flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('student',choices=PUBLIC); ap.add_argument('--bootstrap',type=int,default=400)
    a=ap.parse_args(); run(a.student,a.bootstrap)
