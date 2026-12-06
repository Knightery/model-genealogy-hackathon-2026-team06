"""Raw swap and transferred direction on disjoint prompts. No Henry weights, keys, or submission I/O."""
import json
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parents[2]/'results/PromptSwap/twins'; files={m+a:json.load(open(O/(m+a+'.json'))) for m in 'QG' for a in 'ABZ'}

def v(rows):
 x={(r['p'],r['t']):r for r in rows}
 def val(r):return r['lp']/r['n_bytes']
 return {(r['cap'],r['p']):val(r)-val(x[r['p'],'large']) for r in rows if r['t']=='muse'}

def gap(vv):
 return np.mean([v for (c,_),v in vv.items() if c=='reasoning'])-np.mean([v for (c,_),v in vv.items() if c=='IF'])

def run():
 groups={}; report={}
 for name,r in files.items():
  assert sorted(set(h['p'] for h in r['final'])&set(p for p,_,_ in r['upstream']+r['washout']))==[]
  for f in ('base','early','final'):groups[name,f]=v(r[f])
 common=sorted(set.intersection(*[set(vv) for vv in groups.values()])); assert len(common)==len(next(iter(groups.values()))) and all(set(common)==set(a) for a in groups.values())
 def arr(m,a,stage):return np.array([groups[m+a,stage][p] for p in common])
 for m,u in [('Q','G'),('G','Q')]:
  base=gap(groups[u+'Z','base']); report[m]={'direct':{},'transferred':{},'n':len(common)}
  ap,bp=arr(u,'A','final'),arr(u,'B','final');w=ap-bp;w=w-w.mean();mid=(ap+bp)/2
  for st in ('base','early','final'):
   yy={a:float(gap(groups[m+a,st])-base) for a in 'ABZ'};report[m]['direct'][st]=yy
   scores={a:float(w@(arr(m,a,st)-mid)/(w@w)) for a in 'ABZ'};report[m]['transferred'][st]=scores
  for method in ('direct','transferred'):
   s=report[m][method]['final'];report[m][method]['pair_gap']=s['A']-s['B'];report[m][method]['correct']=int(s['A']>0)+int(s['B']<0);report[m][method]['control_clean']=abs(s['Z'])<min(abs(s['A']),abs(s['B']))
  def mavg(a,st):return float(np.mean([r['lp']/r['n_bytes'] for r in files[m+a][st] if r['t']=='maverick']))
  report[m]['last_stage_gain_on_maverick']={a:mavg(a,'final')-mavg(a,'early') for a in 'ABZ'}
 print(json.dumps(report,indent=2));(O/'readout.json').write_text(json.dumps(report,indent=2)+'\n');return report
if __name__=='__main__':run()
