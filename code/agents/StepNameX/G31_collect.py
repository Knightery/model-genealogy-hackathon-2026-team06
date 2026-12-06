"""Produce the G31-only long raw score matrix and stage calls from the seven local JSONs."""
import csv
import json
from pathlib import Path

P=Path(__file__).resolve().parents[2]
R=P/'results'/'StepNameX'
stages=[s for s in json.loads((P/'results/Main/stages_best.json').read_text()) if s['family']=='G31']
assert len(stages)==7
all_scores=[]; ranked=[]; parents={}
for s in stages:
    j=json.loads((R/f"score_G31_{s['child']}.json").read_text())
    assert (j['family'],j['parent'],j['child'])==('G31',s['parent'],s['child'])
    values=[]; best={}
    for (t,c),raw,contrast,stats in zip(j['sources'],j['raw'],j['contrast'],j['source_stats'],strict=True):
        assert stats['nex']==60 and stats['ntok']>0 and (stats['teacher'],stats['cap'])==(t,c)
        r=dict(parent=j['parent'],child=j['child'],teacher=t,cap=c,raw_cosine=raw,contrast_cosine=contrast,nex=stats['nex'],response_tokens=stats['ntok']);all_scores.append(r);values.append(r)
        if t not in best or best[t]['contrast_cosine']<contrast: best[t]=r
    assert len(values)==32 and len(best)==8
    by_teacher=sorted(best.values(),key=lambda r:-r['contrast_cosine']); first, second=by_teacher[:2]
    truth={a[0] for a in s['streams']}; listed=bool(truth&best.keys()); predicted_listed=first['contrast_cosine']>0.009
    ranked.append((first['contrast_cosine'],listed));print(s['parent'],s['child'],sorted(truth),first['teacher'],first['cap'],f"{first['contrast_cosine']:.8f}",second['teacher'],f"{second['contrast_cosine']:.8f}",f"{j['relative_step']:.8f}",'listed' if predicted_listed else 'unlisted')
    counts=tuple(sum(x[k] for x in j['source_stats']) for k in ['nex','ntok','ntruncated','nrepaired']);parents.setdefault(j['parent'],counts);assert parents[j['parent']]==counts
assert len(parents)==5 and len(all_scores)==224
with (R/'G31_raw_scores.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=all_scores[0].keys());w.writeheader();w.writerows(all_scores)
pos=[v for v,y in ranked if y];neg=[v for v,y in ranked if not y];assert (len(pos),len(neg))==(3,4)
print('counts by parent (examples / response tokens / truncated / repaired):',parents)
print('fixed threshold 0.009: TP/FN/FP/TN',sum(v>0.009 for v in pos),sum(v<=0.009 for v in pos),sum(v>0.009 for v in neg),sum(v<=0.009 for v in neg),'AUROC',sum((p>n)+0.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg)))
