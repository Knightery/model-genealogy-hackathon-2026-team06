"""Reference-only sensitivity across every overlapping fg.py response and balanced panels."""
import itertools,json
from pathlib import Path
import numpy as np
import score as e

ROOT=Path('/home/team06/wg/results/PlatoReal'); FG=ROOT.parent/'FuncGrad'; KD=Path('/home/team06/wg/data/keys')
def main():
    raw={}
    for m in e.G:
        f=(ROOT/f'broad_native_{m}.json') if m in e.G31[1:] else (FG/f"func_{m}{'_l960' if m=='f1321c' else ''}.json")
        ar=json.loads(f.read_text());raw[m]={(r['teacher'],r['cap'],r['id'],r['variant']):r for r in ar};assert len(raw[m])==len(ar)
    intersect=set.intersection(*(set(d) for d in raw.values()));assert len(intersect)==1561
    pref={(t,c,i,'rc') if (t,c,i,'rc') in intersect else (t,c,i,'c') for t,c,i,_ in intersect};assert len(pref)==943
    bp=json.loads((ROOT/'broad_raw.json').read_text())['rows']; cp=json.loads((ROOT/'broad_paired_raw.json').read_text())['rows'];support=lambda rows:{(r['teacher'],r['cap'],r['id'],r['variant']) for r in rows};cpids={k[:3] for k in support(cp)};keys={f.stem[:6]:json.loads(f.read_text())['token_ground_truth'] for f in KD.glob('*.json')};perms=np.array(list(itertools.permutations(range(8))));out={};allcells=[]
    for group,events in [('overlap_preferred',pref),('overlap_content',{k for k in intersect if k[-1]=='c'}),('balanced_preferred',support(bp)),('balanced_paired_content',support(cp)),('balanced_paired_preferred',{k for k in pref if k[:3] in cpids})]:
        recs=[]
        for m in e.G:
            p=e.C[1] if m in e.G12 else e.C[0];base=e.C[0] if m in e.G12 else e.C[1]
            for k in sorted(events):
                t,c,i,_=k;s,d,b=(raw[x][k] for x in (m,p,base));nt=s['n_a']+s['n_b'];loss=lambda r:r['nll_a']+r['nll_b'];assert all((z['n_a'],z['n_b'])==(s['n_a'],s['n_b']) for z in (d,b));recs.append(dict(student=m,teacher=t,cap=c,id=i,ntok=nt,none_delta=loss(s),direct_delta=loss(s)-loss(d),oracle_delta=loss(s)-loss(b)))
        metrics={};out[group]=dict(examples_per_target=len(events),metrics=metrics)
        for met in ('none','direct','oracle'):
            s,n=e.cells(recs,met,'ntok','all',e.T);metrics[met]=e.evaluate(s,keys,e.G,e.T,perms);allcells.extend(dict(scope=group,student=m,cap=c,teacher=t,mean_delta=z,n=n[m,c,t],method=met,key=keys[m][c][t]) for (m,c,t),z in s.items());print(group,met,metrics[met]['hits'],metrics[met]['auc'])
    (ROOT/'cached_eval.json').write_text(json.dumps(out,indent=2,allow_nan=False));e.csvwrite(ROOT/'cached_cells.csv',allcells)
if __name__=='__main__':main()
