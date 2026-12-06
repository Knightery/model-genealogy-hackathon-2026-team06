"""Emit 21 rows in verified stage order with distinct-teacher runner-up, relative norm, and legacy provenance."""
import csv,json,sys
from pathlib import Path
P=Path(__file__).resolve().parents[2]; O=P/'results/StepNameX'
corpus=json.loads((O/'G12_corpus.json').read_text()); stages=json.loads((P/'agents/StepNameX/G12_stages.json').read_text()); rows=[]
for s in stages:
    p,c=s['parent'],s['child'];j=json.loads((O/f'score_G12_{c}.json').read_text());assert (p,c,j['score_version'])==(j['parent'],j['child'],'parent_gradient_1920_repaired'); assert j['source_examples']==[60]*32 and j['source_tokens']==[corpus['source_counts']['__'.join(src)]['ntok'] for src in j['sources']]
    assert j['relative_step']==j['step_norm']/j['parent_norm'] and j['gradient_at']==p and j['parameter_count']==306708480
    by_t={}
    for (t,cap),score in zip(j['sources'],j['contrast'],strict=True):by_t[t]=max((score,cap),by_t.get(t,(-2,'')))
    rank=sorted(by_t,key=lambda t:(-by_t[t][0],t)); t,u=rank[:2]; z=j.get('legacy'); group='hub (reused)' if z else ('base' if p=='1332fa' else 'later');assert bool(z)==j['reused']; truth=','.join(dict.fromkeys(x[0] for x in s['streams']));
    row=dict(parent=p,child=c,edge=group,truth=truth,relative_step=j['relative_step'],top_teacher=t,top_capability=by_t[t][1],top_contrast=by_t[t][0],runner_up=u,runner_contrast=by_t[u][0],legacy_top_teacher='',legacy_top_contrast='',legacy_kind='',legacy_pair_index='')
    if z:
        i=max(range(32),key=z['pair']['contrast'].__getitem__);row.update(legacy_top_teacher=j['sources'][i][0],legacy_top_contrast=z['pair']['contrast'][i],legacy_kind=z['pair']['kind'],legacy_pair_index=z['pair_index_zero_based'])
    rows.append(row)
with (O/'G12_rows.tsv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
print((O/'G12_rows.tsv').read_text(),end='')
