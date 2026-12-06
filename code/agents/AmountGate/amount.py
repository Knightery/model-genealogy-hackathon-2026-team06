"""Public-dose-prior overlay on a frozen isolation entry. No label file used by build; no private data used by fit.

On students where the frozen entry assigns at least two distinct teachers, each to exactly one capability at
p >= .5, use the public median positive amount from comparable calls (p>=.80). It is ONE number in Mtok.
Place the Gaussian centre at the geometric centre of its scored bin. Pick sigma so Phi(mu/sigma) equals the old
presence probability. Abstain everywhere else. Thus the teacher and capability Brier terms cannot change. This
is a labeled public-dose prior, not a new measurement of how many tokens a student was trained on.

Public stage: leave out an entire vendor group when fitting the overlay (baseline itself is frozen, not refit).
Gate: strictly positive pooled lift, a positive lift in two independent vendor groups, no vendor loss, and
max probability error < 1e-12. Freeze one candidate only; no private key imports or server submissions here.
"""
import argparse
import copy
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

P = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(P / 'agents/Scorer'))
import scoremodel as sm

OUT = P / 'results/AmountGate'
BASE = P / 'results/GLMPOC/official/iso_entry_FINAL_candidate.json'
BASE_SHA = 'a21c37b33987c2b9456437ec96af799547627d2138627c5c4f26d3a0cee91c3a'
TEACH = ('large','beam','inkling','muse','ergo','maverick','large3','nemotron')
NORMAL = statistics.NormalDist()


def load(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def fresh(path, obj):
    with path.open('x') as f: json.dump(obj,f,indent=1,allow_nan=False); f.write('\n')


def eligible(row):
    """Single-student decision from unchanged confidences. No cross-student inference or family lookup."""
    found={}
    for t in TEACH:
        active=[(c,row[c][t]) for c in sm.CAPS if t in row.get(c,{}) and sm.cell_view(row[c][t])[0]>=.5]
        if len(active)>1: return []
        if active: found[t]=active[0]
    if len(found)<2: return []
    return [(c,t,p) for t,(c,p) in found.items() if isinstance(p,(int,float)) and .8<=p<1]


def fit(rows, truth, ids):
    # First obtain a median per checkpoint, so a student with more cells has no additional weight.
    student_medians=[]
    for sid in ids:
        doses=[truth[sid][c][t] for c,t,_ in eligible(rows[sid]) if truth[sid][c][t]>0]
        if doses: student_medians.append(statistics.median(doses))
    return statistics.median(student_medians) if student_medians else None


def forecast(row, dose):
    out=copy.deepcopy(row)
    if dose is None: return out,0,0.
    # Interior bins only: the unbounded tail bins don't have a geometric centre.
    hi=next((j for j,e in enumerate(sm.EDGES) if dose<=e),None)
    if hi is None or hi==0: return out,0,0.
    mu=math.sqrt(sm.EDGES[hi-1]*sm.EDGES[hi]); max_delta=0.; n=0
    for c,t,p in eligible(row):
        sd=mu/NORMAL.inv_cdf(p)
        value={'mean':mu,'variance':sd*sd}; change=abs(sm.cell_view(value)[0]-p)
        assert change<1e-12; max_delta=max(max_delta,change); out[c][t]=value; n+=1
    return out,n,max_delta


def pubdata():
    d={}; vendors={}
    for file in sorted((P/'data/keys').glob('*.json')):
        d['henryac/'+file.stem]=load(file)['token_ground_truth']
    for fam,info in load(P/'data/families.json').items():
        for s,v in info.get('split',{}).items():
            if v=='public': vendors['henryac/'+s]=sm.FAMILY_GROUP[fam]
    assert len(d)==9 and set(d)==set(vendors)
    return d,vendors


def public():
    assert sha(BASE)==BASE_SHA; allrows=load(BASE); truth,vendor=pubdata(); rows={s:allrows.get(s,{}) for s in truth}
    vend=sorted(set(vendor.values())); cross={}; fold={}
    def score(r,ids):
        w=sm.weights(list(ids),lambda s:vendor[s]); l={s:sm.student_loss(r[s],truth[s],TEACH) for s in ids}; z={s:sm.student_loss({},truth[s],TEACH) for s in ids};return sm.split_score(l,z,w)
    for g in vend:
        tr=[s for s in truth if vendor[s]!=g]; te=[s for s in truth if vendor[s]==g]; dose=fit(rows,truth,tr); nn=0; before=score(rows,te)
        for s in te:
            cross[s],n,_=forecast(rows[s],dose); nn+=n
        after=score(cross,te); fold[g]={'train_median':dose,'changed_cells':nn,'base':before,'new':after,'gain':after-before}
    base_score=score(rows,truth); cv=score(cross,truth); dose=fit(rows,truth,list(truth)); full={s:forecast(rows[s],dose)[0] for s in truth}
    out={'baseline_sha':BASE_SHA,'baseline':base_score,'pooled_group_out':cv,'full_fit':score(full,truth),'full_public_median_Mtok':dose,'folds':fold,
         'gate':bool(cv>base_score and sum(fold[g]['gain']>1e-9 for g in vend)>=2 and min(fold[g]['gain'] for g in vend)>=-1e-10)}
    OUT.mkdir(exist_ok=True); fresh(OUT/'public.json',out); print(json.dumps(out,indent=1))


def build():
    report=load(OUT/'public.json'); assert report['gate'] and sha(BASE)==report['baseline_sha']==BASE_SHA
    rows=load(BASE); out={}; count=Counter(); md=0.; nb=0
    for sid,row in rows.items():
        pred,n,err=forecast(row,report['full_public_median_Mtok']); out[sid]=pred; count[n]+=1; md=max(md,err); nb+=n
    assert set(out)==set(rows) and len(out)==43 and nb>0
    for s,row in rows.items():
        assert row.keys()==out[s].keys()
        for c,orig in row.items():
            assert orig.keys()==out[s][c].keys()
            for t,p in orig.items(): assert abs(sm.cell_view(p)[0]-sm.cell_view(out[s][c][t])[0]) < 1e-12
    path=OUT/'candidate_public_dose_prior.json'; fresh(path,out)
    info={'status':'frozen; local evaluation only','sha256':sha(path),'baseline_sha':BASE_SHA,'public_median_Mtok':report['full_public_median_Mtok'],'changed_cells':nb,'changed_students':len(out)-count[0],'max_presence_delta':md,'file':str(path.relative_to(P))}
    fresh(OUT/'freeze.json',info); print(json.dumps(info,indent=1))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=('public','build')); a=p.parse_args(); public() if a.mode=='public' else build()
