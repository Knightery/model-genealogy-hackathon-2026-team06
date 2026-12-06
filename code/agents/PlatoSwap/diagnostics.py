"""Descriptive only: reuse of final donor token / answer from mutually known
training facts, and endpoints where randomly chosen layers would be a confound.
No pooling across these rows is an independent-test estimate.
"""
import argparse
import collections
import json
from pathlib import Path


def diagnostics(rdir):
    rs=[json.loads(l) for l in (Path(__file__).parent/'facts.jsonl').read_text().splitlines()]
    native={p.stem[7:]:json.loads(p.read_text()) for p in rdir.glob('native_*.json')}
    stats=collections.defaultdict(collections.Counter)
    for p in sorted(rdir.glob('pair_*.json')):
        j=json.loads(p.read_text());a,b=j['donor'],j['recipient'];e=native[a]['encoded']; train=[i for i,r in enumerate(rs) if r['split']=='train' and native[a]['known'][i] and native[b]['known'][i]]; assert len(train)==j['ntrain']
        token=lambda i:e[i]['prompt'][e[i]['pos']]; prev={token(i) for i in train}; answers={rs[i]['answer'] for i in train}
        for r in j['test']:
            i=r['src']; keys=[f'last_token_seen_{token(i) in prev}', f'answer_seen_{rs[i]["answer"] in answers}'];
            for key in keys:
                st=stats[key]; st['n']+=1
                for c,pred in r['pred'].items(): st[c]+=pred==r['target']
    return dict(stats)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path); d=ap.parse_args().directory; q=diagnostics(d); (d/'diagnostics.json').write_text(json.dumps(q,indent=2));print(q)
