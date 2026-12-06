"""Evaluate checkpoint-isolated *already computed* arrays against public keys; never used to form scores.
Metrics: within-cap teacher top1, cap top1 conditional on known teacher and not all four true,
pairwise concordance, global top1, and losing a forced choice on an empty key. Ties -> stable panel order.
"""
import json
from collections import Counter,defaultdict

import numpy as np

from forward_read import HERE,P,PUBLIC,CAPS,TEACHERS


def readfile(pattern,s):
    f=HERE/(pattern.format(s=s)+'.json');return json.loads(f.read_text()) if f.exists() else None


def evaluate(y,ts,x,g,style=None):
    x=np.array(x,dtype=float);g=np.array(g,dtype=float);m=np.array([[y[c][t] for t in ts] for c in CAPS]); out={}; counts=Counter()
    ti=x.argmax(1);out['top_teacher_per_cap']=[ts[i] for i in ti]; out['global_top']=ts[g.argmax()];out['top_cap_per_teacher']={t:CAPS[i] for t,i in zip(ts,x.argmax(0))};ranks={}
    if m.any():
        counts['union_correct']=int(m[:,g.argmax()].any());counts['union_total']=1;counts['union_uniform_expected']=m.any(0).mean()
    elif not any(v for row in y.values() for k,v in row.items() if k in TEACHERS):counts['empty_key_forced_false_calls']=1
    for i,row in enumerate(m):
        a=x[i];pos=row.astype(bool);neg=~pos
        if not pos.any():continue
        counts['within_cap_correct']+=int(row[ti[i]]);counts['within_cap_total']+=1;counts['within_cap_uniform_expected']+=pos.mean()
        for j in np.flatnonzero(pos):ranks[f'{CAPS[i]}:{ts[j]}']=1+int(np.sum(a>a[j]))
        cmp=a[pos,None]-a[neg][None,:];counts['within_cap_concordance_wins']+=(cmp>0).sum()+.5*(cmp==0).sum();counts['within_cap_pairs']+=cmp.size
        if style in ts:
            keep=np.array([t!=style for t in ts]);z=np.flatnonzero(keep);target=row[keep]
            if target.any():
                counts['excluding_global_style_correct']+=int(target[a[keep].argmax()]);counts['excluding_global_style_total']+=1;counts['excluding_global_style_uniform_expected']+=target.mean()
    for j,t in enumerate(ts):
        if not 0<m[:,j].sum()<4:continue
        counts['cap_given_teacher_correct']+=int(m[x[:,j].argmax(),j]);counts['cap_given_teacher_total']+=1;counts['cap_given_teacher_uniform_expected']+=m[:,j].mean()
        if t==style:
            counts['cap_given_dominant_correct']+=int(m[x[:,j].argmax(),j]);counts['cap_given_dominant_total']+=1
    out['positive_ranks']=ranks;out['counts']={k:float(v) for k,v in counts.items()};return out




def main():
    result={};totals=defaultdict(Counter)
    for s in PUBLIC:
        y=json.loads(next((P/'data/keys').glob(s+'*.json')).read_text())['ground_truth']; result[s]={}
        a=readfile('open_{s}',s);g=readfile('gradient_{s}',s);f=readfile('likelihood_{s}',s)
        dominant=a['global_teacher'] if a else None
        def add(name,ts,x,v):
            o=evaluate(y,ts,x,v,dominant);result[s][name]=o;totals[name].update(o['counts'])
        if a:
            z=np.array(a['bidirectional_affinity']);add('style_raw',TEACHERS,z,z.mean(0));add('style_excess',TEACHERS,a['interaction'],z.mean(0))
            result[s]['open_set']={'p_new':a['p_new_source_upper'],'accepted_teacher':a['call'],'true_teachers':sorted({t for c in CAPS for t in TEACHERS if y[c][t]})}
        for record in [f,readfile('paired_{s}',s)]:
            if not record:continue
            for st,v in record['stats'].items():
                if 'interaction' not in v:continue
                ts=v['teachers'];add(st+'_interaction',ts,v['interaction'],v['global_relative']);add(st+'_raw',ts,v['raw'],np.mean(v['raw'],0))
        if g:
            x=-np.array(g['squared_mean_gradient_U']);add('gradient_stationarity',TEACHERS,x,x.mean(0));d=x-x.mean(0)-x.mean(1,keepdims=True)+x.mean();add('gradient_excess',TEACHERS,d,x.mean(0))
    sums={k:{a:round(v,6) for a,v in t.items()} for k,t in totals.items()};out={'students':result,'total':sums,'scope':'Totals only tally independent predictions against their own public labels; no cross-student inference or null.'}
    # Tiny human-readable inventory; a missing file is not a missed call or a negative key.
    import csv
    with (HERE/'public_forward.csv').open('w') as fcsv:
        fields=['student','file_status','global_teacher','global_hit','reasoning','math','IF','agentic','teacher_given_cap_hits','nonempty_caps','cap_given_teacher_hits','nontrivial_teachers','null_expected_teacher_given_cap']
        w=csv.DictWriter(fcsv,fieldnames=fields);w.writeheader()
        for s,d in result.items():
            r=d.get('flat_after12_interaction')
            if r is None:w.writerow({'student':s,'file_status':'not available'});continue
            z=r['counts'];w.writerow({'student':s,'file_status':'measured','global_teacher':r['global_top'],'global_hit':z.get('union_correct',0),**dict(zip(CAPS,r['top_teacher_per_cap'])),
                'teacher_given_cap_hits':z.get('within_cap_correct',0),'nonempty_caps':z.get('within_cap_total',0),'cap_given_teacher_hits':z.get('cap_given_teacher_correct',0),'nontrivial_teachers':z.get('cap_given_teacher_total',0),'null_expected_teacher_given_cap':z.get('within_cap_uniform_expected',0)})
    (HERE/'public_ranks.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    for k,d in sums.items():print(k,*[f'{d.get(a,0):g}/{d.get(b,0):g}' for a,b in [('within_cap_correct','within_cap_total'),('cap_given_teacher_correct','cap_given_teacher_total'),('cap_given_dominant_correct','cap_given_dominant_total'),('excluding_global_style_correct','excluding_global_style_total'),('union_correct','union_total')]])

if __name__=='__main__':main()
