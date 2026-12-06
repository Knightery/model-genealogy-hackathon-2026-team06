"""Summarize per-capability top-1 and verify the fact map actually used by each graft."""
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path


def summarize(root):
    c = defaultdict(Counter); by = {}
    for row in csv.DictReader((root/'decisions_mid.csv').open()):
        if row['status'] != 'eligible': continue
        counts=c[(row['panel'],row['method'],row['cap'])];counts['n']+=1;counts['k']+=int(row['correct'])
    for (p,m,cap),counts in c.items():by.setdefault(p,{}).setdefault(m,{})[cap]=dict(counts)
    students=json.loads((root/'design.json').read_text()); details={}
    for s in students:
        j=json.loads((root/f'student_swap_{s}.json').read_text()); test=j['test']; modes=('rot','self','shuffle')
        k={m:sum(r['pred'][m]==r['target'] for r in test) for m in modes}
        assert k==j['k'] and j['n']==len(test) and j['student']==s
        details[s]=dict(n=len(test),k=k,fit=j['ntrain'],neutral_fit=j['neutral_train_positions'],support=j['vocab_support'])
    agg={'n':0,'k':Counter(),'wins_vs_shuffle':0}
    for s,t in details.items():
        if s=='untouched':continue
        agg['n']+=t['n'];agg['k'].update(t['k']);agg['wins_vs_shuffle']+=t['k']['rot']>t['k']['shuffle']
    return dict(by_cap=by,swaps=details,trained_swaps=agg)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);d=p.parse_args().root
    (d/'by_cap.json').write_text(json.dumps(summarize(d),indent=2)+'\n')
