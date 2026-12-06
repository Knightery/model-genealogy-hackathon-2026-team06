"""Recount from native/recipient prediction IDs, not stored success flags."""
import argparse
import collections
import json
from pathlib import Path
import statistics


def report(directory):
    out={}; relation=collections.defaultdict(lambda:collections.Counter()); counter=collections.Counter()
    native={p.stem.removeprefix('native_'):json.loads(p.read_text()) for p in directory.glob('native_*.json')}
    facts=[json.loads(s) for s in (Path(__file__).parent/'facts.jsonl').read_text().splitlines()]
    for p in sorted(directory.glob('pair_*.json')):
        j=json.loads(p.read_text()); a,b=j['donor'],j['recipient']; k=collections.Counter(); n=len(j['test']); cs=collections.Counter()
        best=max(v['k'] for v in j['validation']); assert next(v['k'] for v in j['validation'] if v['layers']==j['layers'])==best
        for r in j['test']:
            s,d=r['src'],r['dst']; assert facts[s]['split']==facts[d]['split']=='test'
            assert facts[s]['subject']!=facts[d]['subject'] and facts[s]['relation']==facts[d]['relation']
            for m in a,b:
                for t in s,d: assert native[m]['pred'][t]==native[m]['encoded'][t]['ans']
            target=native[b]['encoded'][s]['ans']; assert target==r['target'] and target[0]!=r['host'][0]
            for mode,ids in r['pred'].items():
                hit=ids==target; assert hit==r[mode]; k[mode]+=hit; relation[r['relation']][mode]+=hit
            relation[r['relation']]['n']+=1
            cs['win_vs_shuffle']+=r['rot'] and not r['shuffle']; cs['lose_vs_shuffle']+=r['shuffle'] and not r['rot']
        counter.update(k); out[f'{a}->{b}']=dict(n=n,**k,**cs,retention=k['rot']/k['self'] if k['self'] else None)
    style={}
    pos={'IF':('large','inkling'),'math':('large','beam'),'agentic':('large','inkling'),'reasoning':('muse','beam')}
    for p in sorted(directory.glob('style_*.json')):
        j=json.loads(p.read_text()); by=collections.defaultdict(dict)
        for r in j['pred']:
            nll=r['nll']; by[r['cap'],r['id']][r['teacher']]=(nll['378bfb']-nll['d0f25b'])/len(r['tokens'])
        ds=collections.defaultdict(list)
        for (c,pid),scores in by.items():
            assert len(scores)==8; u,v=pos[c]; ds[c].append(scores[u]-scores[v])
        def stats(vals): return dict(n=len(vals),positive=sum(v>0 for v in vals),zero=sum(v==0 for v in vals),mean=statistics.mean(vals),values=vals)
        style[j['recipient']]={c:stats(v) for c,v in ds.items()}; style[j['recipient']]['all']=stats(sum(ds.values(),[]))
    return dict(pairs=out,total=dict(n=sum(v['n'] for v in out.values()),**counter),by_relation=dict(relation),style=style)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path); args=ap.parse_args(); d=report(args.directory); (args.directory/'recount.json').write_text(json.dumps(d,indent=2)); print(json.dumps(d['total'])); print({k:(v['all']['positive'],v['all']['n'],v['all']['mean']) for k,v in d['style'].items()})
