import re,sys,json,subprocess,collections
import numpy as np
P='/home/ubuntu/studies/weight-genealogy-20261205'
log=subprocess.run([f'{P}/bin/node','cat ~/wg/logs/StepName_score_c6777c.log ~/wg/logs/StepName_score_7bb2db.log'],capture_output=True,text=True).stdout
T=['beam','ergo','inkling','large','large3','maverick','muse','nemotron']; CAPS=['reasoning','math','IF','agentic']
blocks=re.split(r'\n(?=\[(?:step|from-hub|extra)\])',log); res=[]
for b in blocks:
    m=re.match(r'\[(\S+)\] (\w+) -> (\w+)\s+\|step\|=([\d.]+)',b)
    if not m: continue
    rows=re.findall(r'^\s+(reasoning|math|IF|agentic)\s+((?:[+-]\d\.\d+\s*){8})$',b,re.M)
    if len(rows)<8: continue
    raw=np.array([[float(x) for x in r[1].split()] for r in rows[:4]]); con=np.array([[float(x) for x in r[1].split()] for r in rows[4:8]])
    res.append(dict(kind=m[1],p=m[2],c=m[3],norm=float(m[4]),raw=raw,con=con))
match={'7a7632':'b46506','910f15':'1b0600','a94957':'9082a3','ab8c9a':'cb47cd','5ba3ff':'e1242b','a39835':'b38a45','378bfb':'d0f25b','81ae97':'fa705e'}
def call(r):
    con=r['con']; raw=r['raw']; z=(con-con.mean())/con.std()
    tscore=con.max(0)                       # best contrast per teacher over capabilities
    order=np.argsort(-tscore); t1,t2=order[0],order[1]
    cap=CAPS[int(con[:,t1].argmax())]
    return T[t1],cap,tscore[t1],T[t2],tscore[t2],raw.max()
print(f"{len(res)} pairs parsed")
print(f"{'kind':8s} {'pair':16s} {'|step|':>6s}  {'top teacher':11s} {'cap':9s} {'contrast':>8s}  {'runner-up':11s} {'contrast':>8s}  ratio")
calls={}
for r in res:
    t1,cap,s1,t2,s2,rm=call(r); calls[(r['p'],r['c'])]=(t1,cap,s1,t2,s2)
    print(f"{r['kind']:8s} {r['p']}>{r['c']}  {r['norm']:6.3f}  {t1:11s} {cap:9s} {s1:+8.4f}  {t2:11s} {s2:+8.4f}  {s1/max(s2,1e-4):5.1f}")
print("\nmatched steps across the two families (weight cosine 0.27-0.30 at level 1): same teacher named?")
byc={c:(p,v) for (p,c),v in calls.items()}
for a,b in match.items():
    if a in byc and b in byc: print(f"  {byc[a][0]}>{a}: {byc[a][1][0]:9s}/{byc[a][1][1]:9s} | {byc[b][0]}>{b}: {byc[b][1][0]:9s}/{byc[b][1][1]:9s}  {'AGREE' if byc[a][1][0]==byc[b][1][0] else 'differ'}")
for r in res:
    if r['kind']=='extra':
        print(f"\nextra {r['p']} -> {r['c']} contrast by teacher (max over capabilities / min over capabilities):")
        print("   "+"  ".join(f"{t}:{r['con'][:,i].max():+.4f}/{r['con'][:,i].min():+.4f}" for i,t in enumerate(T)))
        print("   raw table:"); [print("   ",CAPS[i].ljust(9)," ".join(f"{x:+.4f}" for x in r['raw'][i])) for i in range(4)]
