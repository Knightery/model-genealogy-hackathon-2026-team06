"""Ablations of the five-stage pipeline (agents/Final/pipeline.py). Each row removes something, RE-TUNES the public-tuned
constants without it (FableCap's grid and coordinate tuner, same starting values) and reports: public in-sample, public
leave-one-family-out (constants, column mask, energy unit and fork cut re-derived without the held-out family), ONE
private aggregate (by family, teachers / cells found / false / missed at p >= 0.5) and the students whose entry changes.
The private reads are evaluation only: nothing is selected from them.

usage: ablate.py stages        -> results/Final/ablation_stages.md   (whole stages)
       ablate.py ingredients   -> results/Final/ablation.md          (leave-one-ingredient-out + the 'core' row)
"""
import sys, os, json, datetime
import numpy as np
import pipeline as PL
H=PL.R.H                                   # FableCap's scoring harness (public keys; private only through GLMPOC/score.py)
import candidates as CD                    # info_mask, energy_unit (public-derived globals), grid values
P=PL.P; OUT=P+'/results/Final'; PUB=H.PUB; ALL=PL.challenge_ids()
G0=dict(w=[0.15,0.25,0.4],rb_p=[0.7,0.8,0.9])
G9=dict(G0,cap_tau=[0.03,0.05,0.1],cap_p=[0.6,0.7,0.85,0.95],cap_rest=[0.02,0.1],cap_pair=[0.0,0.5],fu_scale=[0.5,0.75,1.0],
        fu_nv=['all','top1'],vis_cells=['hedge','panel'],hv_p=[0,0.8],gate=['weights','none'],name_p=[0.0,0.95],fu_noinfo=[1,0],beam_if_cap=[1,0])
KSTART=dict(PL.K0,cap_tau=0.05,cap_p=0.85,cap_rest=0.05,fu_nv='all',hv_p=0.0,vis_cells='hedge')     # FableCap's starting values
SG={}
for s in ALL:                               # what the public-derived globals read
    st=PL.stages(s); SG[s]={}
    if st['surprise']['panel_u'] is not None: SG[s]['fuu']=st['surprise']['panel_u']
    e=PL.FV._json(f'{P}/results/ThinkWeight/dose_{s}.json').get('energy_total')
    if e is not None: SG[s]['energy']=float(e)
BLANK=dict(instrument=None,trained=None,stages=None,certified=False,earlier_stage=None,streams=None,restored_copy=False,moved_rows=None,closes=False)
def run(id6,K,ab):
    """the five stages with stage outputs edited between them according to the ablation flags."""
    b=PL.s1_bits(id6,K)
    if 'no_bits' in ab or ('no_format_bits' in ab and b['instrument'] in ('parity_comb','grid_snapback')): b=dict(b,**BLANK)
    if 'no_trained_veto' in ab: b=dict(b,trained=None)
    v=PL.s2_voice(id6,K)
    if 'no_style' in ab: v=dict(v,style=np.zeros((4,8)),visible=np.zeros(8))
    if 'no_names' in ab: v=dict(v,names=[])
    s=PL.s3_surprise(id6,K,b)
    if 'no_panel' in ab: s=dict(s,panel_p=None,panel_u=None,resid=None,looks_trained=False)
    if 'no_copy' in ab: s=dict(s,copy_cells=[])
    if 'no_fork' in ab: s=dict(s,forks=[])
    if 'surrogate' in ab:                   # no style: the teacher the panel ranks first plays the visible teacher
        x=np.zeros(8); Pp=s['panel_p']
        if Pp is not None and b['trained'] is not False and s['looks_trained']:
            col=np.nanmax(np.nan_to_num(Pp),0)
            if K.get('fu_noinfo') and K.get('fu_info') is not None: col=col*K['fu_info']
            j=int(col.argmax())
            if col[j]>=0.5: x[j]=1.0
        v=dict(v,visible=x)
    u=PL.s4_subject(id6,K,b,v,s)
    return PL.s5_assembly(K,b,v,s,u)[0]
def fork_cut(ids,f):
    t,cap=f['fork'].split('|')[0],f['fork'].split('@')[1]; F={s:PL._forks().get(s,{}).get(f['fork'],{}).get('lp') for s in ids}
    pos=sorted(F[s] for s in ids if F[s] is not None and H.key_truth(s)[cap].get(t,0)>0); neg=sorted(F[s] for s in ids if F[s] is not None and not H.key_truth(s)[cap].get(t,0)>0)
    return (pos[0]+neg[-1])/2 if pos and neg and pos[0]>neg[-1] else None          # public students do not separate: no rule
def build(ids,K,ab): return {PL.full(s):run(s,K,ab) for s in ids}
def fit(ids,grid,K,ab):
    K=dict(K); K['fu_info']=CD.info_mask(SG,ids); K['e1']=CD.energy_unit(SG,ids); K['forks']=[dict(f,cut=fork_cut(ids,f)) for f in K['forks']]
    best=H.pub_score(build(ids,K,ab),ids)
    for _ in range(2):
        for name,vals in grid.items():
            for x in vals:
                kk=dict(K,**{name:x}); sc=H.pub_score(build(ids,kk,ab),ids)
                if sc>best+1e-9: K,best=kk,sc
    return K,best
def evaluate(name,ab=(),over=None,drop=(),what=''):
    ab=frozenset(ab); grid={k:v for k,v in G9.items() if k not in drop}; K=dict(KSTART,**(over or {})); fams={}; lofo={}
    for s in PUB: fams.setdefault(H.FAMOF[s][0],[]).append(s)
    for members in fams.values():
        k,_=fit([s for s in PUB if s not in members],grid,K,ab)
        lofo.update(build(members,k,ab))
    k,ins=fit(PUB,grid,K,ab); sub=build(ALL,k,ab); r=H.private_report(sub)
    return dict(name=name,what=what,pub_in=round(ins,2),pub_lofo=round(H.pub_score(lofo),2),private=r['private'],fam=r['fam'],T=r['T'],C=r['C'],sub=sub)
def table(rows,full):
    L=['| row | what is removed | public in-sample | public leave-one-family-out | private | A9 | G12 | G31 | L70 | O21 | teachers found / false / missed | cells found / false / missed | entries that change (public + private) |','|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        ch=[s for s in ALL if PL.maxdiff({1:r['sub'][PL.full(s)]},{1:full['sub'][PL.full(s)]})>1e-9]; npub=sum(s in PUB for s in ch)
        L.append(f"| {r['name']} | {r['what']} | {r['pub_in']} | {r['pub_lofo']} | {r['private']} | "+' | '.join(str(r['fam'][f]) for f in ('A9','G12','G31','L70','O21'))
                 +f" | {r['T']['tp']} / {r['T']['fp']} / {r['T']['fn']} | {r['C']['tp']} / {r['C']['fp']} / {r['C']['fn']} | {npub} + {len(ch)-npub}"+(': '+' '.join(ch) if 0<len(ch)<=12 else '')+' |')
    return '\n'.join(L)
def ledger(rows): open(P+'/results/FableCap/private_reads.jsonl','a').write(json.dumps(dict(utc=f"{datetime.datetime.utcnow():%H:%M}",tags=['Final/'+r['name'] for r in rows],by='Cap2 ablate.py (evaluation only)'))+'\n')
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True); mode=sys.argv[1]
    full=evaluate('full','','','',what='nothing (the final candidate)')
    tgt=json.load(open(P+'/results/GLMPOC/official/iso_entry_3_candidate.json'))
    head=f"full pipeline re-tuned by this script: max abs difference to results/GLMPOC/official/iso_entry_3_candidate.json {PL.maxdiff(full['sub'],tgt)}"
    print(head)
    if mode=='stages':
        D=[('1 no VOICE',('no_style','no_names','surrogate'),None,(),'S2 entirely: no style classifier, no self-naming; the teacher the panel ranks first (probability >= 0.5, student looks fine-tuned) plays the visible teacher at 0.95'),
           ('2 no VOICE style, names kept',('no_style','surrogate'),None,(),'style classifier; visible teacher from the panel as in row 1; self-naming kept'),
           ('2b no self-naming',('no_names',),None,('name_p',),'self-naming; style kept'),
           ('3 no SURPRISE',('no_panel','no_copy','no_fork'),None,(),'S3 entirely: panel (probabilities, z, plain residual, looks-fine-tuned), restored-copy contrast, fork: visible and named teachers only'),
           ('3b no panel, fork kept',('no_panel',),None,(),'the reference panel; the fork and the gpt-oss restored-copy contrast stay'),
           ('3c no fork (= v12)',('no_fork',),None,(),'the fork'),
           ('4 no BITS',('no_bits',),None,('gate',),'S1 entirely: no untouched call, no stage counts or gates, no closure, no Llama row capabilities, no gpt-oss restored copy or stream estimate'),
           ('4b no format-specific bits',('no_format_bits',),None,(),'the Llama comb (count, rows) and the gpt-oss grid (copy, energy, count); the power-of-two kick fit of Gemma stays'),
           ('5 no fine-tune-and-compare',(),dict(capmode='none'),(),'the LoRA capability reading and the all-four rule; capability of the visible teacher = hedge with style tie-break, or panel cells (tuned switch)')]
        rows=[full]+[evaluate(n,ab,ov,dr,what=w) for n,ab,ov,dr,w in D]; ledger(rows)
        txt='# Stage-level ablations of the final isolation candidate\n\n'+head+'\n\nEach row removes a whole stage (or part of one), re-tunes the public-tuned constants without it, and is scored once. Public leave-one-family-out re-derives every public-fitted quantity without the held-out family.\n\n'+table(rows,full)+'\n'
        open(OUT+'/ablation_stages.md','w').write(txt); print(txt)
    else:
        D=[('fork',('no_fork',),None,(),'S3 teacher-unique continuation (beam / mathematics)'),
           ('restored-copy cells',(),dict(rb_p=0.0),('rb_p',),'S3/S5 gpt-oss contrast with the restored copy'),
           ('panel hidden teachers',(),dict(fu_scale=0.0),('fu_scale',),'S3/S5 hidden teachers from the panel probabilities'),
           ('plain-residual teacher, no visible',(),dict(nv_p=0.0),(),'S5 top plain-residual teacher of a student without a visible teacher'),
           ('plain-residual teacher, stream estimate',(),dict(hv_p=0.0),('hv_p',),'S5 gpt-oss top plain-residual teacher while the stream estimate allows'),
           ('self-naming',('no_names',),None,('name_p',),'S2 names'),
           ('zone confirmation',(),dict(zone=None),(),'S5 weak style reading capped by the panel'),
           ('column drop',(),dict(fu_noinfo=0),('fu_noinfo',),'S5 panel column without training information'),
           ('single top teacher',(),dict(fu_nv='all'),('fu_nv',),'S5 student without a visible teacher keeps one panel teacher'),
           ('beam / IF cap',(),dict(beam_if_cap=0),('beam_if_cap',),'S4 panel cell cap'),
           ('fine-tune-and-compare',(),dict(capmode='none'),(),'S4 LoRA capability of the visible teacher (with pair and all-four rules)'),
           ('all-four rule',(),dict(flat_p=0.0),(),'S4 flat pattern'),
           ('pair rule',(),dict(cap_pair=0.0),('cap_pair',),'S4 reasoning / mathematics pair'),
           ('capability set',(),dict(capset=None),(),'S4 moved rows (Llama)'),
           ('closure',(),dict(closure=0),(),'S5 closure at the certified count'),
           ('certified stage gate',(),dict(gate10=0),(),'S5 hidden teachers <= certified stages - admitted'),
           ('uncertified weight gate',(),dict(gate='none'),('gate',),'S5 kick-fit one-stage gate (Gemma) and stream budget (gpt-oss)'),
           ('untouched call from weights',('no_trained_veto',),None,(),'S1 trained flag as a veto')]
        rows=[full]+[evaluate('- '+n,ab,ov,dr,what=w) for n,ab,ov,dr,w in D]
        keepers=[d for d,r in zip(D,rows[1:]) if r['pub_lofo']<full['pub_lofo']]; gone=[d for d in D if d not in keepers]
        ab=set(); ov={}; dr=set()
        for n,a,o,d_,w in gone: ab|=set(a); ov.update(o or {}); dr|=set(d_)
        core=evaluate('core',ab,ov,dr,what='everything whose removal does not lower public leave-one-family-out, all at once; kept: '+', '.join(d[0] for d in keepers)); rows.append(core); ledger(rows)
        txt='# Leave-one-ingredient-out ablation of the final isolation candidate\n\n'+head+'\n\nEach row removes one ingredient, re-tunes the public-tuned constants without it and is scored once (private = evaluation only). Last row `core`: only the ingredients whose single removal lowers public leave-one-family-out are kept.\n\n'+table(rows,full)+'\n'
        open(OUT+'/ablation.md','w').write(txt); print(txt)
