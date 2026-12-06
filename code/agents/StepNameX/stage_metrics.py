"""Frozen scoring rule: never fit a cutoff, teacher weight, normalization or layer mask to these labels."""
from pathlib import Path
import json
import math
import argparse
from collections import Counter

P=Path(__file__).resolve().parents[2]; OUT=P/'results/StepNameX'
CAPS={'IF','agentic','math','reasoning'}
TEACHERS={'beam','ergo','inkling','large','large3','maverick','muse','nemotron'}
FAMILIES=('O21','A9','G31','L70','G12'); CUT=.009

def group(t): return 'large3/maverick' if t in {'large3','maverick'} else t

def call(j,s):
    family,p,c=(s[k] for k in ('family','parent','child'))
    assert j['family']==family and j['child'].startswith(c) and j['parent'].startswith(p), (j.get('family'),j.get('parent'),j.get('child'),s)
    assert {tuple(x) for x in j['sources']}=={(t,cap) for t in TEACHERS for cap in CAPS} and len(j['sources'])==len(j['raw'])==len(j['contrast'])==32
    assert all(math.isfinite(v) and abs(v)<=1.000001 for v in j['raw']+j['contrast']) and 0<j['relative_step']<2
    counts=j.get('source_examples') or [x['nex'] for x in j['source_stats']]
    assert counts==[60]*32, (family,p,c,counts)
    assert not j.get('score_version','').startswith('legacy'), (family,p,c)
    assert j.get('gradient_at',j.get('gradient_parent',p)).startswith(p), (family,p,c)
    assert 100_000_000 <= j['parameter_count'] <= 750_000_000 and len(j['parameter_names'])>1
    # Sort ties by teacher, then capability for deterministic behavior. Runner-up is a DIFFERENT teacher.
    scores={t:max((v,cap) for (u,cap),v in zip(j['sources'],j['contrast']) if u==t) for t in TEACHERS}
    rank=sorted(scores,key=lambda t:(-scores[t][0],t)); t,u=rank[:2]; top,cap=scores[t]
    truth=sorted({x[0] for x in s['streams']}); listed='UNLISTED' not in truth
    if not listed: assert truth==['UNLISTED']
    det=top>CUT; right=(t in truth) if listed else None; merged=(group(t) in {group(x) for x in truth}) if listed else None
    return dict(family=family,parent=p,child=c,truth=truth,call=t,top=top,cap=cap,runner_up=u,runner_score=scores[u][0],relative_step=j['relative_step'],named=right,merged=merged,listed=listed,detected=det,decision_correct=det==listed,joint_correct=(det and right) if listed else not det)

def metrics(rows):
    yes=[r for r in rows if r['listed']]; no=[r for r in rows if not r['listed']]; examples=len(yes)*len(no)
    auc_units=sum((a['top']>b['top'])+.5*(a['top']==b['top']) for a in yes for b in no)
    return dict(stages=len(rows),listed=len(yes),unlisted=len(no),named=sum(r['named'] for r in yes),merged=sum(r['merged'] for r in yes),decision=sum(r['decision_correct'] for r in rows),joint=sum(r['joint_correct'] for r in rows),TP=sum(r['detected'] for r in yes),TN=sum(not r['detected'] for r in no),FP=sum(r['detected'] for r in no),FN=sum(not r['detected'] for r in yes),auc=auc_units/examples if examples else None,auc_units=auc_units,auc_pairs=examples,uniform_teacher_expectation=sum(len(r['truth'])/8 for r in yes),majority_baseline=max(len(yes),len(no)))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--require',nargs='*',default=[]); a=ap.parse_args()
    stages=json.loads((P/'results/Main/stages_best.json').read_text()); rows=[]; missing=[]
    for f in FAMILIES:
        for s in (s for s in stages if s['family']==f):
            file=OUT/f"score_{f}_{s['child']}.json"
            if file.exists():rows.append(call(json.loads(file.read_text()),s))
            else:missing.append(s)
    assert not any(s['family'] in a.require for s in missing),missing
    split={f:[r for r in rows if r['family']==f] for f in FAMILIES}
    split.update({'All':rows,'Outside G12':[r for r in rows if r['family']!='G12'],'Excluding 8 hub edges':[r for r in rows if not (r['family']=='G12' and r['parent'] in {'c6777c','7bb2db'})],'Unseen stage identities':[r for r in rows if r['family']!='G12' or r['parent']=='1332fa']})
    result=dict(threshold=CUT,rows=rows,missing=missing,summary={name:metrics(rs) for name,rs in split.items()}); (OUT/'evaluated.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result['summary'],indent=1))

if __name__=='__main__':main()
