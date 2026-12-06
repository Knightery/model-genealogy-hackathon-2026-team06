"""One target per process. First write key-free features. Only --evaluate opens that target's own public key.
Neither another student's text, scores, fits, key, threshold nor a reference distribution of students is used.
"""
import argparse
import csv
import json
from collections import defaultdict
import numpy as np
from forward_read import P,HERE,CAPS,TEACHERS,PUBLIC
from content_read import load,answers,panel,score


def run(s,evaluate):
    T,S,_=load([s]); assert set(S)=={s}; ans={};feat={(c,t):{} for c in CAPS for t in TEACHERS}
    for mode in ['primary','strict']:
        pan=panel({t:answers(T[t],mode)[0] for t in TEACHERS},TEACHERS); sa=answers(S[s],mode)[0];ans[mode]={}
        for c in ('reasoning','math'):
            for r in score(sa,pan,TEACHERS,c)[0]:
                t=r['teacher'];V=r['var'];n=r['n_informative'];ans[mode][c,t]=r
                r['_matched']=[int(sa[pid]==pan[pid][t])-np.mean([sa[pid]==v for u,v in pan[pid].items() if u!=t]) for pid in r['prompt_ids']]
                if mode=='primary':feat[c,t].update(tf_decision_z=round((r['match']-r['expected'])/np.sqrt(1+V),6) if V>=1 else None,tf_decision_n=n,tf_decision_V=V)
    pf=HERE/f'strict_prefix_{s}.json';L={};p=None
    if pf.exists():
        p=json.loads(pf.read_text());assert p['meta']['students_scored']==[s] and not p['meta']['keys_used']
        for r in p['cells']:
            if r['panel']=='R6':
                c,t=r['cap'],r['teacher'];feat[c,t].update(tf_opener_dc=r['dc_logodds'],tf_opener_n=r['n_prompts_paired']);L[c,t]=r
    out=HERE/f'strict_features_{s}.csv'
    with out.open('w') as f:
        w=csv.DictWriter(f,fieldnames=['student','cap','teacher','tf_opener_dc','tf_opener_n','tf_decision_z','tf_decision_n','tf_decision_V']);w.writeheader()
        for (c,t),v in feat.items():w.writerow(dict(student=s,cap=c,teacher=t,**v))
    if not evaluate:return
    y=json.loads(next((P/'data/keys').glob(s+'*.json')).read_text())['ground_truth']; report={'student':s,'features':out.name,'cap_order':CAPS,'answers':{},'prefix':None}
    for mode,records in ans.items():
        hits=trials=otherhits=othertrials=nkey=top=calls=0;differences=[];ids=set();minor=[0,0];selections=[]
        for (c,t),r in records.items():
            if not y[c][t]:continue
            nkey+=1;top+=r['rank']==1;calls+=r['call'];hits+=r['match'];trials+=r['n_informative'];otherhits+=r['others_match'];othertrials+=r['others_n'];ids.update(r['prompt_ids']);minor[0]+=r['match_minority'];minor[1]+=r['n_minority'];differences.extend(r['_matched']);selections.append([c,t,r['rank'],r['match'],r['n_informative']])
        report['answers'][mode]={'keyed':[hits,trials],'nonkeyed_same_prompt':[otherhits,othertrials],'distinct_prompt_ids':sorted(ids),'matched_difference':np.mean(differences) if differences else None,'minority_hits':minor,'called':int(calls),'keyed_cells':nkey,'top1':int(top),'ranks':selections}
    if L:
        values={};wins=n=abswins=absn=top=0;ts=p['meta']['reasoners'];visible={t for t in ts if any(y[c][t] for c in CAPS)}
        for c in CAPS:
            for t in ts:
                if not y[c][t]:continue
                z=L[c,t]['dc_logodds'];others=[L[c,u]['dc_logodds'] for u in ts if not y[c][u]];absent=[L[c,u]['dc_logodds'] for u in ts if u not in visible]
                if z is None:continue
                others=[a for a in others if a is not None];absent=[a for a in absent if a is not None]
                rank=1+sum(a>z for a in others);top+=int(rank==1);values[c+':'+t]=rank
                wins+=sum((z>a)+.5*(z==a) for a in others);n+=len(others);abswins+=sum((z>a)+.5*(z==a) for a in absent);absn+=len(absent)
        a2={t:{r['cap']:r['G_logodds'] for r in p['cells'] if r['panel']=='A8ans' and r['teacher']==t} for t in ('maverick','large3')}
        report['prefix']=dict(ranks=values,top1=[top,len(values)],wins_vs_false_cells=[wins,n],wins_vs_globally_absent=[abswins,absn],answer_pair_G=a2,cross_template=p['meta']['cross_template']['students'][s])
        by=defaultdict(dict)
        for child,pn,c,pid,t,own,off,d in p['per_prompt']:
            assert child==s
            if pn=='R6' and d is not None:
                ref=[L[k,t]['G_logodds'] for k in CAPS if k!=c and L[k,t]['G_logodds'] is not None]
                if ref:by[c,pid][t]=d-np.mean(ref)
        pair_wins=0.;pair_n=0;ids=set()
        for (c,pid),z in by.items():
            for t in z:
                if not y[c][t]:continue
                for u in z:
                    if y[c][u]:continue
                    pair_n+=1;ids.add(pid);pair_wins+=float(z[t]>z[u])+.5*float(z[t]==z[u])
        active=[((c,t),r) for (c,t),r in L.items() if r['dc_logodds_ci95'][0] is not None]
        report['prefix'].update(per_prompt_capcentred_wins=[pair_wins,pair_n],distinct_informative_prompts=len(ids),
              positive_ci_keyed=[sum(r['dc_logodds_ci95'][0]>0 for (c,t),r in active if y[c][t]),sum(y[c][t] for (c,t),r in active)],
              positive_ci_nonkeyed=[sum(r['dc_logodds_ci95'][0]>0 for (c,t),r in active if not y[c][t]),sum(not y[c][t] for (c,t),r in active)])
    (HERE/f'strict_check_{s}.json').write_text(json.dumps(report,indent=1,allow_nan=False)+'\n')
    print(s,report['prefix']['top1'] if report['prefix'] else None,report['answers']['strict']['keyed'],report['answers']['strict']['nonkeyed_same_prompt'])

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('student',choices=PUBLIC);a.add_argument('--evaluate',action='store_true');args=a.parse_args();run(args.student,args.evaluate)
