"""Source-vocabulary isolation probe (not a likelihood; default off).

From the study root, reproduce public analysis (no network/GPU/checkpoint loads):
  OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 .venv/bin/python agents/ThinkWeight/vocab_profile.py --public
Score one future endpoint instead (NPZ score[i]: higher = stronger evidence row i was exposed):
  OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 .venv/bin/python agents/ThinkWeight/vocab_profile.py --scores rows.npz --family G12 --id my_endpoint
Input must be a dense, finite, tokenizer-ID-aligned vector in native tokenizer order;
no IDs may be omitted/reordered. A9 accepts the Solo common row prefix. Model padding is ignored.
The future path never opens a Solo archive, public key, family roster, or other endpoint.
"""
import argparse
import hashlib
import itertools
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('RAYON_NUM_THREADS', '1')
import numpy as np
from scipy.stats import rankdata
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/ThinkWeight'
CAP = ('reasoning', 'math', 'IF', 'agentic')
TEA = ('large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron')
TOK = {'G12': 'gemma12', 'G31': 'gemma12', 'A9': 'a9', 'O21': 'o21', 'L70': 'l70'}
# Explicit public non-controls only. Roster, not learned from key entries.
PUBLIC = {'G12': ('378bfb', 'd0f25b'), 'G31': ('d3b383', 'fc7a68'),
          'O21': ('397bf0', '5ea7dc'), 'L70': ('fe289b',)}
MARK = {x: rf'\b{x}\b' for x in ('beam', 'inkling', 'muse', 'ergo', 'maverick', 'mistral', 'nemotron', 'llama', 'nvidia', 'glm', 'deepseek', 'qwen')}
MARK.update({'large3': r'\blarge\s*3\b', 'large4': r'\blarge\s*4\b', 'think_tags': r'</?(?:think|thinking|reasoning|analysis)>',
             'channel_tokens': r'<\|[^\n<>]{1,40}\|?>|<[^\n<>]{1,40}\|>', 'turn_tags': r'</?(?:start_of_turn|end_of_turn|tool_call|tool_response)>',
             'inst_tags': r'\[/?INST\]', 'code_fence': r'```', 'boxed': r'\\boxed\b'})
PAT = {k: re.compile(v, re.I) for k, v in MARK.items()}
STRIP = re.compile('|'.join('(?:'+v+')' for v in MARK.values()), re.I)
SEED = 607
DRAWS = 999


def dump(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open('w') as f:
        json.dump(obj, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')


def read_teachers():
    groups = defaultdict(dict)
    h = hashlib.sha256()
    # The mixed JSONL puts text_id and kind first. Inspect the header only; never
    # deserialize student records. Fail closed if the layout changes.
    prefix = re.compile(rb'^\{"text_id": "[^"\\]*", "kind": "([^"\\]+)",')
    with (ROOT / 'results/GLMPOC/corpus_raw.jsonl').open('rb') as f:
        for line in f:
            m = prefix.match(line[:200])
            if not m:
                raise ValueError('unknown corpus header; refusing to parse')
            if m[1] != b'teacher':
                continue
            r = json.loads(line)
            assert r['kind'] == 'teacher' and r['source'] in TEA and r['cap'] in CAP
            block = groups[r['cap'], r['prompt_id']]
            if r['source'] in block:
                raise ValueError('duplicate teacher/prompt record')
            block[r['source']] = r
            h.update(line)
    if not groups:
        raise ValueError('no candidate teacher text')
    seen = set()
    for b in groups.values():
        if set(b) != set(TEA) or len({(r['system'], r['user']) for r in b.values()}) != 1:
            raise ValueError('unmatched prompt/teacher panel')
        r = next(iter(b.values()))
        key = (r['system'], r['user'])
        if key in seen:
            raise ValueError('same prompt text under multiple IDs')
        seen.add(key)
    return groups, h.hexdigest()


def markers(groups):
    res = {}
    for c in CAP:
        res[c] = {}
        for t in TEA:
            rows = [b[t] for (cap, _), b in groups.items() if cap == c]
            res[c][t] = d = {}
            for ch in ('user', 'system', 'reasoning', 'content'):
                texts = [r[ch] or '' for r in rows]
                d[ch] = {'docs': len(rows), 'nonempty': sum(bool(x.strip()) for x in texts),
                         'chars': sum(map(len, texts)), 'counts': {}}
                for k, pat in PAT.items():
                    occ = [len(pat.findall(x)) for x in texts]
                    d[ch]['counts'][k] = {'occurrences': sum(occ), 'documents': sum(n > 0 for n in occ)}
            d['finish'] = dict(Counter(r['finish'] for r in rows))
    return {'patterns_case_insensitive': MARK, 'by_cap_teacher': res,
            'note': 'Literal counts on unmodified text; zero is observed absence in this sample. Prompt counts repeat across teachers. No chat-template tokens inserted. Model-family terms are not unique identities.'}


def panel(groups, tok, V, diagnostics):
    """Block files in memory only; primary is common-length final text minus prompt token overlap."""
    clean, mixed, structure = {}, {}, {}
    def enc(s):
        return tok.encode(s or '', add_special_tokens=False).ids
    for k, b in sorted(groups.items()):
        rows = [b[t] for t in TEA]
        prompt = set(enc(rows[0]['user'])) | set(enc(rows[0]['system']))
        finals = [enc(STRIP.sub(' ', r['content'] or '').strip()) for r in rows]
        n = min(128, *map(len, finals))
        if n >= 8:
            clean[k] = [[i for i in ids[:n] if i < V and i not in prompt] for ids in finals]
        if diagnostics:
            # Deliberately confounded: full unbalanced budgets, raw channels, no stripping.
            both = [(enc(r['reasoning']), enc(r['content'])) for r in rows]
            mixed[k] = [[i for i in a+b_ if i < V] for a, b_ in both]
            structure[k] = [[np.log1p(len(a)), np.log1p(len(b_)), not a, not b_,
                             r['finish']=='length', r['finish']=='tool_calls'] for (a,b_),r in zip(both,rows)]
    return clean, mixed, structure


def counts(blocks):
    """Only recurrent training support; document occupancy counts a token at most once per reply."""
    freq, occ = [Counter() for _ in TEA], [Counter() for _ in TEA]
    prompt_occ = Counter()
    for docs in blocks:
        seen = set()
        for j, ids in enumerate(docs):
            vocab = set(ids)
            freq[j].update(ids); occ[j].update(vocab); seen.update(vocab)
        prompt_occ.update(seen)
    total, df = sum(freq, Counter()), sum(occ, Counter())
    ids = np.array(sorted(i for i, p in prompt_occ.items() if p >= 3 and total[i] >= 8
                          and df[i] <= .25 * len(blocks) * len(TEA)), dtype=int)
    if not len(ids):
        raise ValueError('no recurrent low-occupancy rows in training partition')
    f, o = (np.array([[v[i] for i in ids] for v in ls]) for ls in (freq, occ))
    def smooth(a):
        bg = a.sum(0) / a.sum()
        return (a + 8*bg) / (a.sum(1, keepdims=True) + 8)
    return dict(ids=ids, freq=f, occ=o, prompts=np.array([prompt_occ[i] for i in ids]),
                total_tokens=[a.total() for a in freq], docs=len(blocks),
                weights=.5*(smooth(f) + smooth(o)))


def split_keys(dataset, c):
    keys = sorted((k for k in dataset if k[0]==c), key=lambda k: hashlib.sha256(('vocab1:'+k[1]).encode()).digest())
    if len(keys)<6:
        raise ValueError('insufficient complete prompts: '+c)
    n = max(1, len(keys)//3)
    return keys[n:], keys[:n]


def lexical_queries(profile, blocks):
    ids, w = profile['ids'], profile['weights']
    lookup = {int(i): j for j, i in enumerate(ids)}
    contrast = np.log(w / w.mean(0))
    scores = []; empty = 0
    for docs in blocks:
        row = []
        for doc in docs:
            q = [lookup[i] for i in doc if i in lookup]
            empty += not q
            row.append(.5*(contrast[:,q].mean(1) + contrast[:,np.unique(q)].mean(1)) if q else np.zeros(len(TEA)))
        scores.append(row)
    return np.array(scores), empty


def block_null(scores):
    # Score tensor is independent of held-out labels conditional on train and
    # common budgets. Shuffle entire assignments within each cap/prompt block.
    top = scores == scores.max(-1,keepdims=True)
    top = top / top.sum(-1,keepdims=True)
    ranks = rankdata(-scores, axis=-1)
    rng = np.random.default_rng(SEED)
    p = rng.random((DRAWS, *scores.shape[:2])).argsort(-1)
    null = top[np.arange(len(scores))[None,:,None], np.arange(len(TEA)), p].sum((1,2))
    hits = float(np.trace(top, axis1=1, axis2=2).sum())
    return dict(tie_split_hits=hits, n=int(scores.shape[0]*scores.shape[1]),
                true_mean_rank=float(np.diagonal(ranks,axis1=1,axis2=2).mean()),
                null_mean_hits=float(null.mean()), null_95_hits=np.quantile(null,[.025,.975]).tolist(),
                p_ge=float((1+sum(null>=hits))/(1+DRAWS)))


def sanity(clean, mixed, structure):
    res = {}
    for view in ('primary', 'mixed_same_blocks', 'metadata_same_blocks', 'mixed_all', 'metadata_all', 'prompt_only'):
        keys = mixed if view.endswith('_all') else clean
        all_scores = []; by_cap = {}
        for c in CAP:
            train,test = split_keys(keys,c)
            info = {'train_ids':[k[1] for k in train], 'test_ids':[k[1] for k in test]}
            if view.startswith('metadata'):
                a,b = (np.array([structure[k] for k in ks]) for ks in (train,test))
                means = a.mean(0); scale = np.maximum(a.std((0,1)), .1)
                s = -(((b[:,:,None,:] - means)/scale)**2).sum(-1)
            elif view == 'prompt_only':
                # Matched prompt has identical input for every teacher. For ANY
                # prompt-only deterministic ranking balanced top-1 credit is 1/8.
                s = np.zeros((len(test),len(TEA),len(TEA)))
            else:
                z = clean if view=='primary' else mixed
                profile = counts([z[k] for k in train]); info['support'] = len(profile['ids'])
                s,info['queries_without_retained_tokens'] = lexical_queries(profile,[z[k] for k in test])
            by_cap[c] = {**info, **block_null(s)}; all_scores.append(s)
        res[view] = {'by_cap': by_cap, 'overall': block_null(np.concatenate(all_scores))}
    return res


def percentile(x):
    if x.ndim != 1 or not np.isrealobj(x) or not np.issubdtype(x.dtype,np.number) or not np.isfinite(x).all():
        raise ValueError('expected finite real numeric 1-D row score')
    return (rankdata(x)-.5)/len(x)


def usable_size(family, V, n):
    if n < V and not (family=='A9' and n==131072):
        raise ValueError(f'score length {n} does not cover {V} tokenizer IDs')
    return min(V,n)


def public_rows(family, sid, V):
    tied = family in ('G12','G31')
    fields = ('E3s',) if tied else ('E1','E2')
    path = ROOT/'results/Solo'/f"{'tied' if tied else 'untied'}_{family}.npz"
    with np.load(path, allow_pickle=False) as z:
        # Explicit allowlist. Do NOT iterate/read T, E3l, or any other checkpoint.
        arr = [z[f'{field}_{sid}'] for field in fields]
    if len({a.shape for a in arr})!=1:
        raise ValueError('unaligned Solo row features')
    n = usable_size(family, V, len(arr[0]))
    return sum(percentile(a[:n]) for a in arr)/len(arr), list(fields)


def matrix(x):
    return {c:dict(zip(TEA,map(float,v))) for c,v in zip(CAP,x)}


def endpoint(profiles, x):
    raw, nuisance, id_only = [], [], []
    for c in CAP:
        p = profiles[c]; ids,w = p['ids'],p['weights']
        # Structure-only expected row percentile on this cap's supported tokens,
        # pooled within 4 token-ID rank bins x 3 comparable log-count bands.
        ibin = np.minimum(3,(rankdata(ids)*4-1).astype(int)//len(ids))
        bin_id = 3*ibin + np.minimum(2,np.floor(np.log2(p['freq'].sum(0)/8)).astype(int))
        y = x[ids]
        mean = np.bincount(bin_id,weights=y)/np.maximum(1,np.bincount(bin_id))
        raw.append(w@y); nuisance.append(w@mean[bin_id]); id_only.append(w@(ids/len(x)))
    raw,nu,ids = map(np.array,(raw,nuisance,id_only))
    adj = raw-nu
    def center(a): return a-a.mean(1,keepdims=True)
    pri = center(adj)
    return {'primary':matrix(pri), 'raw_hybrid_alignment':matrix(raw),
            'structure_only':matrix(center(nu)), 'token_id_only_no_student':matrix(center(ids)),
            'cap_vs_other_caps_same_teacher':matrix((adj-adj.mean(0))*4/3),
            'teacher_mean_across_caps':dict(zip(TEA,map(float,pri.mean(0)))),
            'cap_mean_before_teacher_centering':dict(zip(CAP,map(float,adj.mean(1))))}


def profile_summary(profiles):
    res = {}
    for c,p in profiles.items():
        w = p['weights']; sim = w@w.T; norms = np.sqrt(sim.diagonal()); sim /= np.outer(norms,norms)
        res[c] = {'prompts_per_teacher': p['docs'], 'tokens_before_support_by_teacher':p['total_tokens'],
                  'eligible_rows':len(w.T), 'teacher_cosines':sim.tolist(),
                  'token_id':p['ids'].tolist(), 'n_distinct_prompts':p['prompts'].tolist(),
                  'frequency_counts_by_teacher':p['freq'].tolist(), 'occupied_documents_by_teacher':p['occ'].tolist()}
    return res


def key_metrics(S,Y):
    scores = np.asarray(S); positive = np.asarray(Y,dtype=bool)
    flat = scores.reshape(len(scores),-1); lab = positive.reshape(len(scores),-1)
    ranks = rankdata(-scores,axis=-1); flat_ranks = rankdata(flat,axis=-1)
    def top(s, y):
        hits = (s==s.max(-1,keepdims=True)); return (hits*y).sum(-1)/hits.sum(-1)
    active = positive.any(-1); any_t = positive.any(1); npos=lab.sum(1)
    auc = (np.sum(flat_ranks*lab,axis=1)-npos*(npos+1)/2)/(npos*(flat.shape[1]-npos))
    return {'macro_student_cell_auc':float(auc.mean()),
            'active_cap_teacher_top1_hits':float(top(scores,positive)[active].sum()),
            'active_cap_n':int(active.sum()), 'positive_cell_mean_within_cap_rank':float(ranks[positive].mean()),
            'pooled_teacher_top1_hits':float(top(scores.mean(1),any_t).sum()), 'students':len(scores),
            'positive_cells':int(positive.sum())}


def evaluate(students):
    labels, fams = [], []
    for sid,d in students.items():
        path, = (ROOT/'data/keys').glob(sid+'*.json')
        key = json.loads(path.read_text())['ground_truth']
        labels.append([[bool(key[c][t]) for t in TEA] for c in CAP]); fams.append(d['family'])
    Y = np.array(labels)
    def arr(field): return np.array([[[v[field][c][t] for t in TEA] for c in CAP] for v in students.values()])
    S=arr('primary'); base={field:key_metrics(arr(field),Y) for field in ('primary','raw_hybrid_alignment','structure_only','token_id_only_no_student')}
    ranks=rankdata(-S,axis=-1)
    out={}
    for i,sid in enumerate(students):
        out[sid]={'positive_ranks_by_cap':{c:{t:ranks[i,j,k] for k,t in enumerate(TEA) if Y[i,j,k]} for j,c in enumerate(CAP)},
                  **key_metrics(S[i:i+1],Y[i:i+1])}
    def summary(draws, exact):
        return {k:{'mean':float(np.mean(v)), 'q025_q975':np.quantile(v,[.025,.975]).tolist(),
                   'p_ge':float((sum(np.asarray(v)>=base['primary'][k])+(not exact))/(len(v)+(not exact)))}
                for k,v in ((k,[d[k] for d in draws]) for k in ('macro_student_cell_auc','active_cap_teacher_top1_hits','pooled_teacher_top1_hits'))}
    rng=np.random.default_rng(SEED); perm=[]
    for _ in range(DRAWS):
        # Shared teacher permutation preserves public teacher/cap/endpoint overlap.
        perm.append(key_metrics(S,Y[:,:,rng.permutation(len(TEA))]))
    grp=[tuple(i for i,f in enumerate(fams) if f==g) for g in dict.fromkeys(fams)]
    swaps=[]
    for p in itertools.product(*(itertools.permutations(ix) for ix in grp)):
        idx=np.arange(len(Y)); idx[list(itertools.chain.from_iterable(grp))]=list(itertools.chain.from_iterable(p))
        swaps.append(key_metrics(S,Y[idx]))
    return {'by_public_id':out,'methods':base,'shared_teacher_name_null':summary(perm,False),
            'exact_within_family_endpoint_swap':{'n':len(swaps),'metrics':summary(swaps,True)}}


METHOD = {'version':'source-vocab-v1','enabled_by_default':False,'teacher_axis':TEA,'capability_axis':CAP,
          'features':'E1 = ridge input-to-output embedding map relative row residual; E2 = signed log output/input norm minus local median (2001); E3s = abs(tied row norm minus local median, 2001). Larger is hypothesized exposure for all; no label-based sign choice.',
          'mapping':'Midrank (rank - 0.5)/n over tokenizer-aligned rows; equal E1/E2 average or E3s alone. Future scalar uses identical midrank. Not a calibrated change probability or likelihood.',
          'profile':'Primary: eight identical prompts, content only, strip specified markers, equal prefix=min(128, shortest cleaned final), require >=8 tokens; subtract prompt token set. Per-cap require >=8 occurrences and >=3 distinct prompt IDs, <=25% of response documents. Per teacher normalize frequency and document occupancy separately with 8 pseudocounts in pooled background proportions each, average 1:1.',
          'score':'Weighted mean row percentile minus token-ID quartile x pooled count-band expectation (8-15,16-31,32+) in same cap; center across candidates in cap. Higher=more aligned. No joint assignment constraint; all 32 ordering scores retained.',
          'sanity':'Hash-sort eligible prompt IDs per cap; reserve floor(n/3) for testing. Train-only support/smoothing. Query = normalized count and binary occupancy means of log profile/mean profile; all-empty ties count, fractional top-1. Metadata = nearest standardized cap-specific teacher centroid of channel lengths/emptiness and finish. Prompt-only is analytic balanced null.',
          'exposure':'If N iid draws from mixture f=sum(alpha*f_tc), E[touched_i]=1-(1-f_i)^N. Unknown N, sampling/channel, saturation, shared support, optimizer persistence and pretraining confound inversion. Per-reply occupancy downweights repetition but is not checkpoint occupancy. Similar profiles and nonlinear saturation do not identify dose, attribution or mixture fractions; top-ranked is not evidence for a unique source.',
          'failure':'Fixed diagnostic only: tiny selected matched-final panels, weak row proxies, correlated cells/endpoints and family structure. No calibrated likelihood, threshold, absence call or posterior, no submission; retain default-off unless independent endpoint validation beats structure/null.'}


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    mode=ap.add_mutually_exclusive_group(required=True); mode.add_argument('--public',action='store_true'); mode.add_argument('--scores',type=Path)
    ap.add_argument('--family',choices=TOK); ap.add_argument('--id'); args=ap.parse_args()
    if args.public and (args.family or args.id): ap.error('--family/--id only apply to --scores')
    if args.scores and (not args.family or not args.id or not re.fullmatch(r'[A-Za-z0-9_.-]{1,96}',args.id)): ap.error('--scores requires --family and a filename-safe --id')
    corpus,digest=read_teachers(); students={}; refs={}; audit={}
    if args.public:
        dump('vocab_profile_markers.json',markers(corpus))
    for fam in PUBLIC if args.public else [args.family]:
        name=TOK[fam]; tok=Tokenizer.from_file(str(ROOT/'data'/f'tokenizer_{name}.json')); V=tok.get_vocab_size()
        if args.scores:
            with np.load(args.scores, allow_pickle=False) as z: a=z['score']
            n=usable_size(fam,V,len(a)); inputs={args.id:(percentile(a[:n]),['score'])}
        else:
            inputs={sid:public_rows(fam,sid,V) for sid in PUBLIC[fam]}; n=len(next(iter(inputs.values()))[0])
        if name not in refs:
            clean,mixed,structure=panel(corpus,tok,n,args.public)
            profiles={c:counts([d for (cc,_),d in clean.items() if cc==c]) for c in CAP}
            refs[name]=profiles
            if args.public:
                audit[name]=sanity(clean,mixed,structure)
        for sid,(x,fields) in inputs.items():
            students[sid]={'family':fam,'tokenizer':name,'row_count':len(x),'fields':fields,**endpoint(refs[name],x)}
        if args.public:
            print(f'{fam}: scored {len(inputs)} public endpoints',flush=True)
    head={'method':METHOD,'teacher_subset_sha256':digest}
    if args.public:
        dump('vocab_profile_public.json',{**head,'students':students})  # score files frozen before opening keys
        dump('vocab_profile_support.json',{'teacher_axis':TEA,'by_tokenizer':{n:profile_summary(p) for n,p in refs.items()}})
        dump('vocab_profile_sanity.json',{'seed':SEED,'null_draws':DRAWS,'by_tokenizer':audit})
        ev=evaluate(students); dump('vocab_profile_eval.json',ev); print(json.dumps(ev['methods'],indent=1))
    else:
        dump(f'vocab_profile_endpoint_{args.id}.json',{**head,'students':students})
        print(OUT / f'vocab_profile_endpoint_{args.id}.json')


if __name__=='__main__':
    main()
