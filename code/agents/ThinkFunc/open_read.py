"""One checkpoint + the candidate teachers; exact rank under the *new-source exchangeability* null.
.venv/bin/python agents/ThinkFunc/open_read.py 378bfb
No answer keys, private data, shared base or learnt multi-checkpoint reference.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from forward_read import P,HERE,TEACHERS,CAPS,PUBLIC,js
# Only the raw-channel parser. Do NOT use classify.py's reference-model classifier.
sys.path.insert(0, str(P/'agents/FwdGain'))
from classify import split


def texts(s):
    src={u:{} for u in [*TEACHERS,s]}
    with (P/'results/GLMPOC/corpus_raw.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            if (r['source'] in TEACHERS and r['kind']=='teacher') or (r['source']==s and r['kind']=='student'):
                src[r['source']][r['prompt_id']]=(r['cap'],((r['reasoning'] or '')+'\n\n'+(r['content'] or '')).strip()[:1200])
    path='results/GLMPOC/corpus_raw.jsonl'
    if not src[s]:
        file=next((f for loc in ('FwdGain','FuncGrad') if (f:=P/f'results/{loc}/gen_{s}.json').is_file()),None)
        if file is None: raise FileNotFoundError(f'No default generations for {s}')
        path=str(file.relative_to(P))
        for r in json.loads(file.read_text()):
            a,b=split(r['text']); pid=r['id']
            if pid in src[s]: raise ValueError(f'{path}: multiple rows for {pid}')
            src[s][pid]=(r['cap'],(a+'\n\n'+b).strip()[:1200])
    return src,path


def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def run(s):
    src,path=texts(s); names=TEACHERS+[s]; ns=len(names)
    ps=sorted(set.intersection(*(set(v) for v in src.values())))
    ps=[p for p in ps if all(src[u][p][1] for u in names)]
    vec=HashingVectorizer(n_features=2**16,analyzer='char',ngram_range=(3,4),binary=True,lowercase=False,alternate_sign=False)
    bycap=[]; counts=[]
    for c in CAPS:
        ms=[]; n=[]
        for parity in (0,1):
            ids=[p for p in ps if src[s][p][0]==c and int(p.rsplit('-',1)[-1])%2==parity]
            if not ids: raise ValueError(f'empty {c} fold {parity}')
            n.append(len(ids))
            m=np.vstack([np.asarray(vec.transform([src[u][p][1] for p in ids]).mean(0)).ravel() for u in names]); ms.append(norm(m-m.mean(0)))
        counts.append(n); bycap.append(ms[1]@ms[0].T) # directional: odd queries vs even supports, same for all 9
    cube=np.array(bycap); k=cube.mean(0); np.fill_diagonal(k,-np.inf)
    top=k.max(1); rank=int((top>=top[-1]-1e-12).sum())
    # More stable, bidirectional matrix for presence/cap affinity, NOT the conformal rank.
    aff=(cube[:,-1,:-1]+cube[:,:-1,-1])/2; interaction=aff-aff.mean(0)-aff.mean(1,keepdims=True)+aff.mean()
    teacher_recovery=int((cube.mean(0)[:-1,:-1].argmax(-1)==np.arange(ns-1)).sum())
    res={'student':s,'generations':path,'teacher_order':TEACHERS,'cap_order':CAPS,'n_complete_even_odd':counts,
         'global_directional_numerators':js(top),'p_new_source_upper':rank/ns,'rank_numerator':rank,'nominal_alpha':1/ns,
         'call':(TEACHERS[k[-1,:-1].argmax()] if rank==1 else None),'bidirectional_affinity':js(aff),'interaction':js(interaction),
         'global_teacher':TEACHERS[aff.mean(0).argmax()],'raw_top':[TEACHERS[j] for j in aff.argmax(1)],
         'excess_top':[TEACHERS[j] for j in interaction.argmax(1)],'odd_to_even_teacher_identity_over_8':teacher_recovery}
    dest=HERE/f'open_{s}.json'; tmp=dest.with_suffix('.tmp'); tmp.write_text(json.dumps(res,indent=1,allow_nan=False)+'\n'); tmp.replace(dest)
    print(s, 'n=',sum(map(sum,counts)),'rank_new=',rank,'of',ns,'source_call=',res['call'],'global=',res['global_teacher'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('student',choices=PUBLIC);run(ap.parse_args().student)
