"""Decode one successful and one unsuccessful matched swap per ordered pair."""
from pathlib import Path
import json, os
from tokenizers import Tokenizer
from infer import MODELS, OUT, facts

rows=facts(); examples=[]
for path in sorted(OUT.glob('pair_*.json')):
    pair=json.loads(path.read_text()); a,b=pair['donor'],pair['recipient']
    snap=Path(json.loads((OUT/f'native_{b}.json').read_text())['snapshot']); tok=Tokenizer.from_file(str(snap/'tokenizer.json'))
    for example in ('transfer','miss'):
        for r in pair['test']:
            if r['self'] and not r['random'] and not r['shuffle'] and r['rot']==(example=='transfer'):
                s,d=rows[r['src']],rows[r['dst']]
                examples.append(dict(direction=f'{a}->{b}',kind=example,src=r['src'],dst=r['dst'],source_subject=s['subject'],host_prompt=d['prefix']+d['subject']+d['suffix'],target=s['answer'],pred={m:tok.decode(ids,skip_special_tokens=False) for m,ids in r['pred'].items()}));break
(OUT/'gate_examples.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False)+'\n')
