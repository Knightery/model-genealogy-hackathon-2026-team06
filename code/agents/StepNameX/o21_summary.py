"""Summarize frozen O21 scores against stages_best, without using labels in gradient computation."""
from pathlib import Path
import json
import math

root = Path(__file__).resolve().parents[2]
truth = [s for s in json.loads((root/'results/Main/stages_best.json').read_text()) if s['family']=='O21']
out = root/'results/StepNameX'
summary = []
for s in truth:
    j = json.loads((out/f"score_O21_{s['child']}.json").read_text())
    assert j['parent']==s['parent'] and j['child']==s['child']
    source = list(map(tuple, j['sources']))
    assert len(set(source))==32 and all(st['nex']==60 and st['ntok']>0 for st in j['source_stats'])
    t,c,_ = s['streams'][0]; rec = dict(parent=s['parent'], child=s['child'], truth=[t,c], relative_step=j['relative_step'])
    for typ in ('raw','contrast'):
        values = j[typ]; order = sorted(range(32),key=values.__getitem__,reverse=True)
        assert len(values)==32 and all(math.isfinite(v) and abs(v)<=1 for v in values)
        seen=set(); teachers=[]
        for i in order:
            if source[i][0] not in seen:
                seen.add(source[i][0]); teachers.append((*source[i],values[i]))
        rec[typ] = dict(teacher_ranking=teachers,truth_rank=next((i+1 for i,row in enumerate(teachers) if row[0]==t),None),truth_cell=(values[source.index((t,c))] if (t,c) in source else None))
    rec.update(parent_self_delta_l2=j['parent_self_delta_l2'], n_self_checked=j['n_self_checked'], n_orientation_checks=len(j['orientation_checks']), max_direct_to_transposed_ratio=max(x['direct_l2']/x['transposed_l2'] for x in j['orientation_checks']), parameter_count=j['parameter_count'])
    items=[r for st in j['source_stats'] for r in st['items']]
    rec.update(nex=len(items),ntok=sum(x['n_tok'] for x in items),truncated=sum(x['truncated'] for x in items),prefix_cropped=sum(bool(x['prefix_dropped']) for x in items),repaired=sum(x['repaired'] for x in items))
    print(s['parent'],s['child'], 'rank',rec['contrast']['truth_rank'],'top2',rec['contrast']['teacher_ranking'][:2], 'relstep',round(j['relative_step'],7)); summary.append(rec)
assert len({tuple(row.values()) for row in [dict((k,r[k]) for k in ('nex','ntok','truncated','prefix_cropped','repaired')) for r in summary]})==1
(out/'o21_summary.json').write_text(json.dumps(summary,indent=1,allow_nan=False)+'\n')
