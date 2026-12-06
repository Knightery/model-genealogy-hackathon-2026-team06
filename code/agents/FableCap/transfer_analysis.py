"""Why public-tuned style constants transfer badly, and the Llama false teacher: features only (no private key is read here)."""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'/home/ubuntu/studies/weight-genealogy-20261205/agents/FableCap')
from fc import *; import harness as H, signals
sg=signals.all_signals(); out=[]
def pr(*a):
    s=' '.join(str(x) for x in a); print(s); out.append(s)
# (a) teacher-level style maxima on public, by key
f=[];t=[]
for s in H.PUB:
    k=H.key_truth(s); mx=sg[s]['S'].max(0)
    for j,tn in enumerate(TEACH):
        (t if any(k[c].get(tn,0)>0 for c in CAPS) else f).append((round(float(mx[j]),3),s,tn))
pr('(a) PUBLIC teacher-level style maximum. In key, sorted:',sorted(t,reverse=True)[:8],'... lowest in-key above 0.2:',[x for x in sorted(t) if x[0]>0.2][:1])
pr('    NOT in key, top 5:',sorted(f,reverse=True)[:5])
pr('    in-key teachers below 0.2 (hidden):',len([x for x in t if x[0]<0.2]),'of',len(t))
# (b) cells and teachers inside the public gap, by split
lo=max(x[0] for x in f); hi=min(x[0] for x in t if x[0]>lo)
pr(f'(b) public gap: ({lo}, {hi}); any cut inside it gives the same public teacher calls.')
for sp in ('public','private'):
    tz=[(s,sg[s]['fam'],tn,round(float(sg[s]['S'].max(0)[j]),3),round(float(sg[s]['se'][sg[s]['S'][:,j].argmax(),j]),3),sg[s]['nseed']) for s in sg if sg[s]['split']==sp for j,tn in enumerate(TEACH) if lo<=sg[s]['S'].max(0)[j]<hi]
    pr(f'    {sp} teacher maxima inside [{lo},{hi}) (student, family, teacher, max, s.e. over prompts, seeds):',tz)
for a,b in ((0.3,0.4),(0.4,0.5)):
    for sp in ('public','private'):
        cz={}
        for s in sg:
            if sg[s]['split']!=sp: continue
            n=int(((sg[s]['S']>=a)&(sg[s]['S']<b)).sum())
            if n: cz[sg[s]['fam']]=cz.get(sg[s]['fam'],0)+n
        pr(f'    {sp} cells with style in [{a},{b}) by family:',cz)
pc=[(s,c,tn,round(float(sg[s]['S'][i,j]),2),int(H.key_truth(s)[c].get(tn,0)>0)) for s in H.PUB for i,c in enumerate(CAPS) for j,tn in enumerate(TEACH) if 0.3<=sg[s]['S'][i,j]<0.4]
pr('    public cells in [0.3,0.4) with key bit:',pc)
pc=[(s,c,tn,round(float(sg[s]['S'][i,j]),2),int(H.key_truth(s)[c].get(tn,0)>0)) for s in H.PUB for i,c in enumerate(CAPS) for j,tn in enumerate(TEACH) if sg[s]['S'][i,j]>=0.4]
pr('    public cells >= 0.4 with key bit:',pc, '-> true',sum(x[4] for x in pc),'of',len(pc))
# (c) visible-teacher rows: which prompt type is the style argmax vs key (public)
for s in H.PUB:
    k=H.key_truth(s); S=sg[s]['S']
    for j,tn in enumerate(TEACH):
        if S[:,j].max()>=0.3:
            pr(f'(c) {s} {sg[s]["fam"]} visible {tn}: style by prompt type',np.round(S[:,j],2).tolist(),'min/max',round(float(S[:,j].min()/S[:,j].max()),2),'key caps',[c for c in CAPS if k[c].get(tn,0)>0],'argmax',CAPS[int(S[:,j].argmax())])
for s in sorted(sg):
    if sg[s]['split']!='private': continue
    S=sg[s]['S']
    for j,tn in enumerate(TEACH):
        if S[:,j].max()>=0.3: pr(f'    private {s} {sg[s]["fam"]} visible {tn}:',np.round(S[:,j],2).tolist(),'min/max',round(float(S[:,j].min()/S[:,j].max()),2),'caps>=0.3:',int((S[:,j]>=0.3).sum()))
# (d) seed-to-seed spread of a cell mean (students with three seeds) and Llama detail
df=pd.read_pickle(P+'/results/FableCap/style_samples.pkl'); df=df[df.cap.isin(CAPS)]
sd=[]
for s,g in df.groupby('student'):
    if g.tag.nunique()<3: continue
    m=g[g.tag.isin(['s0','s1','s2'])].groupby(['tag','cap'])[[f'p_{t}' for t in TEACH]].mean()
    v=m.groupby('cap').std(ddof=1).values; mu=m.groupby('cap').mean().values
    sd+=list(v[(mu>0.2)&(mu<0.5)])
pr(f'(d) seed-to-seed s.d. of a 60-prompt cell mean, cells with mean 0.2-0.5, {len(sd)} cells: median {np.median(sd):.3f}, 90th pct {np.percentile(sd,90):.3f}')
for s in ('fb32c4','9a2b75','fe289b'):
    S=sg[s]['S']; se=sg[s]['se']
    pr(f'    {s} seeds {sg[s]["nseed"]}:', {tn:[f'{S[i,j]:.2f}+-{se[i,j]:.2f}' for i in range(4)] for j,tn in enumerate(TEACH) if S[:,j].max()>=0.2}, 'other',np.round(sg[s]['other'],2).tolist())
open(P+'/results/FableCap/transfer_analysis.txt','w').write('\n'.join(out)+'\n')
