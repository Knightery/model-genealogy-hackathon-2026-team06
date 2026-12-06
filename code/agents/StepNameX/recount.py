import json,glob,os,sys,numpy as np
P='/home/ubuntu/studies/weight-genealogy-20261205'
st=json.load(open(P+'/results/Main/stages_best.json'))
truth={s['child'][:6]:s for s in st}
CUT=0.009
rows=[]
for f in sorted(glob.glob('sx_scores/score_*.json')):
    j=json.load(open(f)); ch=j['child'][:6]; s=truth.get(ch)
    if s is None: print('no truth for',f); continue
    src=[tuple(x) for x in j['sources']]; con=np.array(j['contrast'],float); raw=np.array(j['raw'],float)
    T=sorted({t for t,_ in src})
    best={t:max(con[i] for i,(tt,c) in enumerate(src) if tt==t) for t in T}
    order=sorted(T,key=lambda t:-best[t])
    listed=sorted({t for t,c,d in s['streams'] if t!='UNLISTED'})
    if 'delta_l2' in j: rel=j['delta_l2']/j['parent_l2']
    elif 'step_norm' in j: rel=j['step_norm']/j['parent_norm']
    else: rel=float('nan')
    # merged maverick+large3
    bm=dict(best); m=max(bm.pop('maverick'),bm.pop('large3')); bm['mav|l3']=m
    om=sorted(bm,key=lambda t:-bm[t]); lm=sorted({('mav|l3' if t in('maverick','large3') else t) for t in listed})
    grad_at=j.get('gradient_at') or j.get('gradient_parent') or j['parent']
    rows.append(dict(fam=j['family'],parent=j['parent'][:11],child=ch,listed=listed,call=order[0],top=best[order[0]],ru=order[1],ruv=best[order[1]],rel=rel,
        ok=(order[0] in listed) if listed else None, okm=(om[0] in lm) if listed else None,
        rank=min(order.index(t)+1 for t in listed) if listed else None, legacy=bool(j.get('legacy') or j.get('reused')), nstream=len(s['streams'])))
insample={'5ba3ff','81ae97','a39835','378bfb','e1242b','fa705e','b38a45','d0f25b'}
print(f"{'fam':4s} {'parent>child':20s} {'truth':16s} {'call':9s} {'top':>8s} {'runner-up':16s} {'rel step':>9s}  result")
for r in rows:
    tr='+'.join(r['listed']) if r['listed'] else 'UNLISTED'
    det=r['top']>CUT
    res=(('teacher OK' if r['ok'] else f"teacher WRONG (true rank {r['rank']})")+('' if det else ', below cut')) if r['listed'] else ('abstain OK' if not det else 'FALSE detection')
    print(f"{r['fam']:4s} {r['parent']+'>'+r['child']:20s} {tr:16s} {r['call']:9s} {r['top']:+8.4f} {r['ru']+' '+format(r['ruv'],'+.4f'):16s} {r['rel']*100:8.3f}%  {res}{'  [in-sample]' if r['child'] in insample else ''}")
def summ(sel,label):
    L=[r for r in sel if r['listed']]; U=[r for r in sel if not r['listed']]
    if not sel: return
    a=sum(r['ok'] for r in L); am=sum(r['okm'] for r in L)
    det=sum(r['top']>CUT for r in L); fd=sum(r['top']>CUT for r in U)
    if L and U:
        auc=np.mean([ (l['top']>u['top'])+0.5*(l['top']==u['top']) for l in L for u in U]); aucs=f"{auc:.3f} ({len(L)}x{len(U)} pairs)"
    else: aucs='n/a'
    print(f"{label:28s} teacher first {a}/{len(L)} (merged {am}/{len(L)}); cut 0.009: listed detected {det}/{len(L)}, unlisted false detections {fd}/{len(U)}; AUROC {aucs}")
print()
for fam in ['O21','A9','G31','G12','L70']: summ([r for r in rows if r['fam']==fam and r['child'] not in insample], fam+' (out of sample)')
summ([r for r in rows if r['child'] not in insample],'POOLED out of sample')
summ([r for r in rows if r['child'] in insample],'G12 hub stages (in sample)')
