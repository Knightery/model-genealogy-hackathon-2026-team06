"""Validate local deliverables independently of the inference code; print smoke means."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import statistics

P = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('model')
parser.add_argument('--variants', default='c,flat')
parser.add_argument('--smoke-only', action='store_true')
parser.add_argument('--tokenizer', help='Pinned tokenizer.json for independent c/flat token counts')
args = parser.parse_args()
base = P / 'results' / 'TeacherWB'
rows = {r['text_id']: r for r in map(json.loads, (P/'results/GLMPOC/corpus_raw.jsonl').open())}
variants = args.variants.split(',')
expected = {(k,v) for k,r in rows.items() for v in variants if v=='flat' or r['content' if v=='c' else 'reasoning']}
tok = None
if args.tokenizer:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)

def records(path):
    with gzip.open(path,'rt') as f:
        for line in f:
            j = json.loads(line)
            assert j.keys() == {'text_id','variant','n_prefix','n_a','lp_a','n_b','lp_b','tok_lp'}
            a, b, vals = j['n_a'], j['n_b'], j['tok_lp']
            assert j['n_prefix'] > 0 and 0 <= a <= a+b == len(vals) <= 512
            if tok and j['variant'] in ('c','flat'):
                r = rows[j['text_id']]
                text = r['content'] if j['variant']=='c' else (r['reasoning']+'\n\n'+r['content']).strip()
                assert b == min(512,len(tok.encode(text,add_special_tokens=False).ids))
            assert j['variant']=='rc' or (a == 0 and j['lp_a'] == 0)
            for seq, total in [(vals[:a],j['lp_a']), (vals[a:],j['lp_b'])]:
                assert all(math.isfinite(x) and x<=0 and x==round(x,4) for x in seq)
                assert math.isfinite(total) and abs(math.fsum(seq)-total)<=0.000050001*len(seq)+1e-10
            yield j

smoke=list(records(base/f'{args.model}.smoke.jsonl.gz'))
assert len({j['text_id'] for j in smoke})==20
stats=defaultdict(lambda: [0,0,0.0]); matched=defaultdict(dict)
for j in smoke:
    r=rows[j['text_id']]; assert r['priority']==0
    s,v=r['source'],j['variant']; t=j['n_a']+j['n_b']; lp=j['lp_a']+j['lp_b']
    a=stats[s,v]; a[0]+=1; a[1]+=t; a[2]+=lp
    matched[v,r['prompt_id']][s]=lp/t
print('source variant rows tokens mean_logprob')
for (s,v),(k,n,lp) in sorted(stats.items()): print(s,v,k,n,f'{lp/n:.6f}')
for v in variants:
    ds=[a[args.model]-statistics.mean(x for s,x in a.items() if s!=args.model) for (vv,p),a in matched.items() if vv==v and args.model in a and len(a)>1]
    print(v,'own minus mean other; matched prompts',len(ds),'positive',sum(d>0 for d in ds),'average',statistics.mean(ds) if ds else None)
if not args.smoke_only:
    counts=Counter(); tokens=Counter(); last_priority=0; seen=set()
    for j in records(base/f'{args.model}.jsonl.gz'):
        k=j['text_id']; v=j['variant']; assert (k,v) not in seen; seen.add((k,v)); pr=rows[k]['priority']; assert pr>=last_priority; last_priority=pr
        counts[pr,v]+=1; tokens[pr,v]+=len(j['tok_lp'])
    assert seen==expected, (len(expected-seen),len(seen-expected))
    print('VERIFIED',len(seen),'of',len(expected),'lines;',len({k for k,v in seen}),'of',len(rows),'texts')
    for k in sorted(counts): print(k,'lines',counts[k],'tokens',tokens[k])
