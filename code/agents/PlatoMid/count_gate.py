"""Recount complete answers, check train/val/test hygiene, freeze the gate decision."""
import argparse, hashlib, itertools, json, math
from pathlib import Path
from scipy.stats import binomtest

MODELS = ('q15','q3','sm17')

def recount(out):
    factpath = Path(__file__).parent/'facts.jsonl'
    rows = [json.loads(l) for l in factpath.read_text().splitlines()]
    digest = hashlib.sha256(factpath.read_bytes()).hexdigest()
    key = lambda r: ' '.join(r['subject'].casefold().split())
    sets = {s:{key(r) for r in rows if r['split']==s} for s in ('train','val','test')}
    assert not any(x&y for x,y in itertools.combinations(sets.values(),2))
    ns = {m:json.loads((out/f'native_{m}.json').read_text()) for m in MODELS}
    assert all(o['sha256']==digest for o in ns.values())
    results = []
    for a,b in itertools.permutations(MODELS,2):
        pair = json.loads((out/f'pair_{a}_{b}.json').read_text()); assert pair['sha256']==digest
        A,B=ns[a],ns[b]; known=lambda i: all(o['encoded'][i] and o['encoded'][i]['ans']==o['pred'][i] for o in (A,B))
        assert pair['train']==[i for i,r in enumerate(rows) if r['split']=='train' and known(i)]
        for sp,pairs in [('val',pair['val_pairs']),('test',pair['test_pairs'])]:
            s,d=zip(*pairs); assert len(set(s))==len(set(d))==len(s)
            for i,j in pairs:
                assert known(i) and known(j) and rows[i]['split']==rows[j]['split']==sp
                assert all(rows[i][k]==rows[j][k] for k in ('relation','prefix','suffix')) and B['encoded'][i]['ans'][0]!=B['encoded'][j]['ans'][0]
        hit=lambda p,i:p==B['encoded'][i]['ans']
        ks=[sum(hit(p,i) for p,(i,j) in zip(v['pred'],pair['val_pairs'],strict=True)) for v in pair['validation']]
        assert len(ks)==25 and ks==[v['k'] for v in pair['validation']] and pair['layers']==pair['validation'][ks.index(max(ks))]['layers']
        win={m:[] for m in ['rot','self','random','shuffle','unchanged']}
        for r,(i,j) in zip(pair['test'],pair['test_pairs'],strict=True):
            assert (i,j)==(r['src'],r['dst']) and r['target']==B['encoded'][i]['ans']
            for m,w in win.items():
                w.append(hit(r['pred'][m],i)); assert w[-1]==r[m]
        n=len(pair['test'])
        pvals={}; discord={}
        for m in ('random','shuffle'):
            h=sum(x and not y for x,y in zip(win['rot'],win[m])); l=sum(not x and y for x,y in zip(win['rot'],win[m])); discord[m]=[h,l]
            pvals[m]=float(binomtest(h,h+l,.5,alternative='greater').pvalue) if h+l else 1.
        results.append(dict(a=a,b=b,layers=pair['layers'],ntrain=len(pair['train']),v_k=max(ks),v_n=len(pair['val_pairs']),n=n,counts={m:sum(w) for m,w in win.items()},restitch=pair['native_restitch']['k'],discordant=discord,p=pvals))
    # Bonferroni across six ordered directions and two negative controls; require both.
    for r in results:
        r['pass']=max(r['p'].values())<.05/12
    return dict(facts=len(rows),sha256=digest,native={m:sum(o['known']) for m,o in ns.items()},rows=results)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dir',type=Path); o=p.parse_args().dir
    result=recount(o);(o/'gate_summary.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
