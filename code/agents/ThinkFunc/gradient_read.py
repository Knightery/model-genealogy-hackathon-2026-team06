"""A directly identifiable stationarity test without an extra backward pass.
At the *first* flat target token, the other seven teachers define the token set where
we turn on a vocabulary bias b_v. The FwdGain selected-token log scores are sufficient
for every nonzero coordinate of the gradient in this restricted perturbation family.
It is not the gradient of the full checkpoint. No keys or other checkpoints are read.
"""
import argparse
import gzip
import json
from collections import defaultdict

import numpy as np

from forward_read import CAPS,TEACHERS,PUBLIC,TOK,P,HERE,corpus,js
from span_read import spans,check_span


def run(s):
    src=P/f'results/FwdGain/lp_{s}.jsonl.gz'; fam=json.loads(src.with_name(f'lp_{s}.meta.json').read_text())['family']
    rows=corpus(); pmap=defaultdict(dict);side=spans(s,fam)
    with gzip.open(src,'rt') as inp:
        for line in inp:
            a=json.loads(line)
            if a['variant']!='flat' or not a['tok_lp']: continue
            r=rows[a['text_id']]; z=check_span(side[a['text_id'],'flat'],a)
            if z['straddle']:continue
            v=z['target_ids'][0]
            pmap[(r['cap'],r['prompt_id'])][r['source']]=(v,float(a['tok_lp'][0]))
    cnt=np.zeros((4,8),int); mass=np.zeros((4,8)); coverage=np.zeros_like(mass); norm=np.zeros_like(mass); full=np.zeros_like(mass)
    max_lp_spread=0.; n_bad=[]
    for c,cap in enumerate(CAPS):
        batch=[v for (cc,p),v in pmap.items() if cc==cap and len(v)==len(TEACHERS)]
        vocab=sorted({v for d in batch for v,_ in d.values()}); index={v:i for i,v in enumerate(vocab)}
        for t,name in enumerate(TEACHERS):
            gs=[]; cover=[]; pm=[]
            for i,d in enumerate(batch):
                pi=defaultdict(list)
                for other,(v,lp) in d.items():
                    if other!=name: pi[v].append(lp)
                g=np.zeros(len(vocab)); mass_i=0
                for v,lps in pi.items():
                    max_lp_spread=max(max_lp_spread,max(lps)-min(lps)); prob=np.mean(np.exp(lps)); mass_i+=prob
                    g[index[v]]=prob-(v==d[name][0])
                if mass_i>1.01: n_bad.append([c,t,i]);continue
                gs.append(g);pm.append(mass_i);cover.append(d[name][0] in pi)
            n=len(gs);cnt[c,t]=n
            if n<2: norm[c,t]=full[c,t]=coverage[c,t]=mass[c,t]=np.nan;continue
            gs=np.array(gs); fl=np.sum(gs**2); norm[c,t]=(np.sum(gs.sum(0)**2)-fl)/(n*(n-1)); full[c,t]=fl/n
            mass[c,t]=np.mean(pm);coverage[c,t]=np.mean(cover)
    res={'student':s,'teacher_order':TEACHERS,'cap_order':CAPS,'counts':cnt.tolist(),'panel_mass':js(mass),
         'teacher_event_covered':js(coverage),'squared_mean_gradient_U':js(norm),'mean_squared_sample_gradient':js(full),
         'dropped_gt_1_01_mass':len(n_bad),'max_logp_range_replicates':max_lp_spread}
    dest=HERE/f'gradient_{s}.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(res,indent=1,allow_nan=False)+'\n');tmp.replace(dest)
    print(s,'gradient min top', [TEACHERS[i] for i in norm.argmin(1)],'teacher event coverage',float(np.nanmean(coverage)),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('student',choices=PUBLIC);run(ap.parse_args().student)
