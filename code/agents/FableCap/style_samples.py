"""Per-sample style probabilities (IsoPipe's classifier: 8 teachers + 'other') for every scored student, with seed tag and prompt id.
Output results/FableCap/style_samples.parquet (student, tag, cap, pid, p_<class>...)."""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'/home/ubuntu/studies/weight-genealogy-20261205/agents/FableCap')
from fc import *
sys.path.insert(0,P+'/agents/IsoPipe'); sys.path.insert(1,P+'/agents/FuncGrad')
import features as F
from iso_style import render, CH
import collections
S=F.students(); rows=F.corpus()
clf,classes=F.style_clf(rows)
by=collections.defaultdict(list)
for r in rows:
    if r['kind']=='student': by[r['source']].append(dict(cap=r['cap'],reasoning=r.get('reasoning') or '',content=r.get('content') or '',pid=r['prompt_id'],tag='s0'))
recs=[]
for sid,(fam,sp) in sorted(S.items()):
    id6=sid[:6]; rs=list(by.get(id6,[]))
    if not rs:
        for f in (f'{F.FG}/gen_{id6}.json', f'{P}/results/FuncGrad/gen_{id6}.json'):
            if os.path.exists(f):
                raw=json.load(open(f)); g=F.gen_rows(f)
                for o,r in zip(raw,g): r.update(pid=o.get('id',''),tag='s0')
                rs=g; break
    for tag in ('s1','s2','probe'):
        f=f'{F.IP}/gen_{id6}_{tag}.json'
        if os.path.exists(f):
            try:
                raw=json.load(open(f)); g=F.gen_rows(f)
                for o,r in zip(raw,g): r.update(pid=o.get('id',''),tag=tag)
                rs+=g
            except Exception as e: print('SKIP',f,repr(e)[:80])
    txt=[render(r['reasoning'] or '', r['content'] or '', 'think')[:CH] for r in rs]
    keep=[i for i,t in enumerate(txt) if t.strip()]
    if not keep: continue
    pr=np.zeros((len(rs),len(classes))); pr[np.ix_(keep,clf.classes_)]=clf.predict_proba(np.array([txt[i] for i in keep],dtype=object))
    for i in keep:
        d=dict(student=id6,family=fam,split=sp,tag=rs[i]['tag'],cap=rs[i]['cap'],pid=rs[i]['pid'],has_r=int(bool(rs[i]['reasoning'].strip())),nchar=len(txt[i]))
        d.update({f'p_{c}':pr[i,j] for j,c in enumerate(classes)}); recs.append(d)
df=pd.DataFrame(recs); df.to_pickle(P+'/results/FableCap/style_samples.pkl')
print(len(df), df.groupby('tag').student.nunique().to_dict(), classes)
import pickle; pickle.dump((clf,classes),open(P+'/results/FableCap/style_clf.pkl','wb'))
