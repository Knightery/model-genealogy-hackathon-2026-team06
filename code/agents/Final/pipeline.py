"""Isolation pipeline: ONE checkpoint -> {capability: {teacher: probability}} in five stages, the same for every student.

  S1 BITS      what the stored weights say: fine-tuned or untouched; number of training stages and whether that count is
               certified; where the format allows, a pre-fine-tuning copy and the capabilities whose token rows moved.
               The only family-specific code: one instrument per storage format (constants `instruments`).
  S2 VOICE     what the checkpoint writes unprompted: teacher style of its own samples, the names it gives itself.
  S3 SURPRISE  what it finds unsurprising: panel of teacher text against unrelated public models, the contrast with its
               own restored copy (if S1 has one), teacher-unique continuations (forks).
  S4 SUBJECT   which capability each teacher was used for: fine-tune-and-compare for visible teachers, panel cells for
               hidden ones, the capability set from moved rows (if S1 has them).
  S5 ASSEMBLY  the one place where evidence becomes probabilities.

Every constant is in constants.json (value, stage, data it was set on, provenance). Feature files are read with
FableCap's per-checkpoint readers (agents/FableCap/frozen_v9/predict.py, imported) and the decision helpers of
agents/Cap2/rule_c2.py (visible, cap_weights, trained_signature); the control flow of rule_c2.predict and the fork merge
of agents/Opening/rule.py are moved into the stages below, live branches only. No answer key and no scoring code is used.

usage: pipeline.py --out results/Final/entry.json      the 43 challenge students
       pipeline.py --out FILE --ids ID6 [ID6 ...]      any checkpoints (e.g. the eight held-out Gemma-12B files)
       pipeline.py --check                             reproduction check against the target entry and the holdout row
       pipeline.py --manifest                          write MANIFEST.md
"""
import sys, os, json, argparse, itertools, functools
import numpy as np
P='/home/ubuntu/studies/weight-genealogy-20261205'; HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,P+'/agents/Cap2'); sys.path.insert(0,P+'/agents/FableCap/frozen_v9')
import predict as FV          # FableCap's frozen feature readers: style_table, cap_table, rollback_table, _json, FAM
import rule_c2 as R           # decision helpers: visible, cap_weights, trained_signature
CAPS,TEACH,FAM=FV.CAPS,FV.TEACH,FV.FAM
SPEC=json.load(open(HERE+'/constants.json'))
def constants(over=None):
    K={k:v['value'] for k,v in SPEC.items()}; K.update(over or {})
    K['zone']=tuple(K['zone']) if K.get('zone') else None
    if K.get('fu_info') is not None: K['fu_info']=np.array(K['fu_info'],float)
    return K
K0=constants()
_style=functools.lru_cache(None)(FV.style_table); _lora=functools.lru_cache(None)(FV.cap_table); _copy=functools.lru_cache(None)(FV.rollback_table)
@functools.lru_cache(None)
def _forks(): return json.load(open(P+'/results/Opening/fork.json'))['feat']

# ---------------------------------------------------------------- S1 BITS
def _kick_fit(id6,d,K):
    """Gemma: power-of-two (binade-boundary) kick fit of the stored values. Gives a stage count that is not certified:
    it is used only as 'is there an earlier stage under the last one'."""
    n=d.get('n_kicks')
    return {} if n is None else dict(stages=int(n),earlier_stage=int(n)>=2)
def _parity_comb(id6,d,K):
    """Llama-70B: erosion of the vendor's tie-to-even parity comb. Certified stage count (unless flagged a lower bound)
    and, per capability, whether its marker token rows moved (contrast against the permutation-null maximum)."""
    out={}
    if d.get('n_kicks') is not None: out.update(stages=int(d['n_kicks']),certified=not bool(d.get('n_kicks_is_lower_bound')),closes=True)
    c=FV._json(f'{P}/results/RowKick/caps_{id6}.json')
    if c: out['moved_rows']=dict(contrast=np.array([float(c[x]['contrast']) for x in CAPS]),null_max=np.array([float(c[x]['null_max']) for x in CAPS]))
    return out
def _grid_snapback(id6,d,K):
    """gpt-oss: the MXFP4 storage grid. Snapping the weights back gives a restored (pre-fine-tuning) copy; its residual
    energy in units of one public key stream estimates the streams; the attention comb gives the stage count."""
    out={}
    if d.get('n_kicks') is not None: out.update(stages=int(d['n_kicks']),certified=not bool(d.get('n_kicks_is_lower_bound')))
    if os.path.exists(f'{P}/results/ThinkWeight/lp_rollback_{id6}.jsonl.gz'): out['restored_copy']=True
    e=FV._json(f'{P}/results/ThinkWeight/dose_{id6}.json').get('energy_total')
    if e is not None and K.get('e1'): out['streams']=int(round(float(e)/K['e1']))
    return out
INSTRUMENTS=dict(kick_fit=_kick_fit,parity_comb=_parity_comb,grid_snapback=_grid_snapback)
def s1_bits(id6,K=K0):
    """-> trained (True / False / None), stages, certified, earlier_stage (uncertified readings), streams (estimate),
    restored_copy, moved_rows, closes (the certified count may close the stream list: parity comb only)."""
    fam=FAM.get(id6,(None,None))[0]; name=K['instruments'].get(fam)
    b=dict(family=fam,instrument=name,trained=None,stages=None,certified=False,earlier_stage=None,streams=None,restored_copy=False,moved_rows=None,closes=False)
    if name is None: return b
    d=FV._json(f'{P}/results/WeightFable/dose_{id6}.json')
    if d.get('trained') is not None: b['trained']=bool(float(d['trained'])>=K['trained_cut'])
    b.update(INSTRUMENTS[name](id6,d,K))
    return b

# ---------------------------------------------------------------- S2 VOICE
def s2_voice(id6,K=K0):
    """-> style (4x8 mean teacher-style probability of the student's own samples per prompt type), visible (8,), names."""
    S=_style(id6); have=S is not None
    if S is None: S=np.zeros((4,8))
    ft=FV._json(P+'/results/IdentLeak/features.json').get(id6) or {}; nm={'ink':'inkling','mis':'large','muse':'muse'}
    names=[nm[k] for k in nm if ft.get(k) is not None and ft[k]>K['name_cuts'][k]]
    return dict(style=S,visible=R.visible(S,K),names=names,have_samples=have)

# ---------------------------------------------------------------- S3 SURPRISE
def s3_surprise(id6,K,bits):
    """-> panel_p / panel_u (4x8 calibrated probability and z of teacher text against the unrelated public models),
    resid (plain panel residual), looks_trained, copy_cells (top cells of the contrast with the restored copy), forks."""
    pan=FV._json(P+'/'+K['panel_file']).get(id6) or FV._json(P+'/'+K['panel_file'].replace('.json','_holdout.json')).get(id6)
    out=dict(panel_p=None,panel_u=None,resid=None,looks_trained=False,copy_cells=[],forks=[]); rms=None
    if pan and 'p' in pan:
        out['panel_p']=np.array(pan['p'],float); out['panel_u']=np.array(pan['u'],float); rms=pan.get('rms_z1')
    pl=FV._json(P+'/'+K['plain_file']).get(id6)
    if pl and 'resid' in pl: out['resid']=np.array(pl['resid'],float)
    elif pan and 'resid' in pan: out['resid']=np.array(pan['resid'],float)
    out['looks_trained']=bool(rms>=K['rms_cut']) if rms is not None else bool(out['resid'] is not None and R.trained_signature(out['resid'])<=K['nv_g'])
    Z=_copy(id6) if bits['restored_copy'] else None
    if Z is not None:
        flat=np.argsort(-np.nan_to_num(Z,nan=-1e9),axis=None)[:2]
        out['copy_cells']=[(int(i),int(j)) for i,j in zip(*np.unravel_index(flat,Z.shape)) if Z[i,j]>=K['rb_cut']]
    for f in K['forks']:        # teacher-unique continuations: called when the student's log-probability is above the public cut
        lp=_forks().get(id6,{}).get(f['fork'],{}).get('lp')
        if lp is not None and f.get('cut') is not None and lp>=f['cut']: out['forks'].append(f)
    return out

# ---------------------------------------------------------------- S4 SUBJECT
def s4_subject(id6,K,bits,voice,surprise):
    """-> visible_cells {teacher: P(capability | teacher)} (fine-tune-and-compare, all-four pattern, hedge, ties by style),
    panel_cells (4x8, beam / IF capped), name_hedge, resid_caps {teacher: capabilities}, cap_set (from moved rows)."""
    Rt=_lora(id6); sig=dict(S=voice['style'],fup=surprise['panel_p'])
    if Rt is not None: sig['cap']=Rt
    vis={j:R.cap_weights(sig,j,K) for j in range(8) if voice['visible'][j]>0}
    Pm=None
    if surprise['panel_p'] is not None:
        Pm=np.nan_to_num(surprise['panel_p']).copy()
        if K.get('beam_if_cap',0): jb=TEACH.index('beam'); Pm[2,jb]=min(Pm[2,jb],max(Pm[0,jb],Pm[1,jb],Pm[3,jb]))
    hedge={}
    for t in voice['names']:    # a named teacher without cell evidence: hedge, ties broken by the panel z
        j=TEACH.index(t); u=np.nan_to_num(surprise['panel_u'][:,j]) if surprise['panel_u'] is not None else np.zeros(4)
        hedge[j]=K['name_p']*K['w']+1e-4*(u-u.min())/max(np.ptp(u),1e-9)
    F=surprise['resid']; rc={}
    if F is not None:
        col=np.nanmax(F,0); rc={j:[int(i) for i in np.argsort(-F[:,j]) if F[i,j]>=K['nv_k']*col[j]] for j in range(8)}
    cs=None; mr=bits['moved_rows']
    if K.get('capset') and mr is not None and bits['certified'] and np.isfinite(mr['contrast']).all() and 0<bits['stages']<4:
        cw,nm,n=mr['contrast'],mr['null_max'],int(bits['stages']); order=[int(i) for i in np.argsort(-cw)]
        cs=[i for i in order if cw[i]>nm[i]][:n]; cs+=[i for i in order if i not in cs][:n-len(cs)]
    return dict(lora=Rt,visible_cells=vis,panel_cells=Pm,name_hedge=hedge,resid_caps=rc,cap_set=cs)

# ---------------------------------------------------------------- S5 ASSEMBLY
def _bayes(m,q,K):
    a,b=K['bayes']; m=np.clip(np.asarray(m,float),0,1); q=max(q,m.max()); top=int(m.argmax()); v=m.copy(); v[top]=(a*q+b*m[top])/(a+b)
    return v
def _used(M,Q): return sum(max(1,int((M[:,j]>=0.5).sum())) for j in range(8) if Q[j]>0)      # streams already explained
def s5_assembly(K,bits,voice,surprise,subject):
    """-> (entry, M 4x8 cell marginals, Q (8,) teacher presence)."""
    S,x=voice['style'],voice['visible']; Q=K['qhi']*x; M=np.zeros((4,8)); Pp=surprise['panel_p']
    trained=False if bits['trained'] is False else surprise['looks_trained']          # a weights-based 'untouched' call vetoes
    # a weak S2 reading counts only up to its S3 confirmation
    if K['zone'] is not None and Pp is not None:
        smax=np.nan_to_num(S).max(0)
        for j in range(8):
            if x[j]>0 and K['zone'][0]<=smax[j]<K['zone'][1]: Q[j]=min(Q[j],float(np.nanmax(Pp[:,j])))
    for j,w in subject['visible_cells'].items(): M[:,j]=Q[j]*w
    # cells of the contrast with the restored copy, only when the top one names a style-visible teacher (or there is none)
    cells=surprise['copy_cells']; vis=[j for j in range(8) if x[j]>=1]
    if cells and K['rb_p']>0 and (not K['rb_gate'] or not vis or cells[0][1] in vis):
        for i,j in cells: M[i,j]=max(M[i,j],K['rb_p']); Q[j]=max(Q[j],K['rb_p'])
    named=[]
    if voice['names'] and K.get('name_p',0)>0:
        for t in voice['names']: j=TEACH.index(t); named.append(j); Q[j]=max(Q[j],K['name_p'])
    # S1's certified count: hidden teachers <= stages - teachers already admitted
    g=max(0,int(bits['stages'])-int((Q>0).sum())) if (K.get('gate10') and bits['certified']) else None
    # plain residual: the top teacher of a student with no visible teacher that looks fine-tuned; with a visible
    # teacher only while S1's stream estimate exceeds the streams already explained
    F=surprise['resid']
    if F is not None and (K['nv_p']>0 or K['hv_p']>0) and not (g is not None and Q.max()>0):
        if Q.max()>0: p=K['hv_p']; budget=0 if bits['streams'] is None else int(bits['streams'])-_used(M,Q)
        else: p=K['nv_p'] if trained else 0.0; budget=4
        for _ in range(K['hid_k']):
            if p<=0 or budget<1: break
            col=np.where(Q>0,-np.inf,np.nanmax(F,0)); j=int(col.argmax())
            if not np.isfinite(col[j]) or col[j]<=0: break
            caps=subject['resid_caps'][j][:budget]; Q[j]=p; M[caps,j]=p*K['nv_c']; budget-=len(caps)
    # hidden teachers from the panel: never for a student called untouched; columns without training information are
    # dropped; admitted only where S1 says an earlier stage exists
    Pm=subject['panel_cells']
    if Pm is not None and K.get('fu_scale',0)>0 and (x.max()>0 or trained):
        info=K.get('fu_info') if K.get('fu_noinfo',0) else None; Q0=Q.copy(); novis=x.max()==0; cands={}
        for j in range(8):
            if x[j]>0 or (novis and K.get('fu_nv')=='top1' and Q0[j]==0): continue
            cands[j]=K['fu_scale']*Pm[:,j]*1.0*(1.0 if info is None else info[j])
        if novis: allow=None
        elif g is not None: allow=g
        elif K.get('gate')!='weights': allow=None
        elif bits['earlier_stage'] is not None: allow=8 if bits['earlier_stage'] else 0
        elif bits['streams'] is not None: allow=max(0,int(bits['streams'])-_used(M,Q0))
        else: allow=None
        keep=sorted(cands,key=lambda j:-cands[j].max())
        if allow is not None: keep=[j for j in keep if Q0[j]>0][:8]+[j for j in keep if Q0[j]==0][:allow]
        for j in keep: M[:,j]=np.fmax(M[:,j],cands[j]); Q[j]=max(Q[j],float(cands[j].max()))
    for j in named:
        if M[:,j].max()<K['name_p']*K['w']: M[:,j]=subject['name_hedge'][j]
    # one stream per stage inside S4's capability set: every capability to one present teacher, every teacher at least one
    cs=subject['cap_set']; T=[j for j in range(8) if Q[j]>0]
    if cs is not None and T:
        n=len(cs)
        if len(T)<=n:
            best=max((a for a in itertools.product(range(len(T)),repeat=n) if len(set(a))==len(T)),key=lambda a:sum(M[i,T[t]] for i,t in zip(cs,a)))
            pick=[(i,T[t]) for i,t in zip(cs,best)]
        else: pick=[(cs[int(np.argmax([M[i,j] for i in cs]))],j) for j in T]
        N=M.copy(); N[:,T]=0.0
        for i,j in pick: N[i,j]=Q[j]
        M=N
    # closure at S1's certified count
    if K.get('closure') and bits['closes'] and bits['certified']:
        V=np.array([_bayes(M[:,j],Q[j],K) if (Q[j]>0 or M[:,j].max()>0) else np.zeros(4) for j in range(8)]).T; keep=V>=K['closure']
        if bits['stages']>0 and int(keep.sum())==int(bits['stages']): M,Q=np.where(keep,M,0.0),np.where(keep.any(0),Q,0.0)
    e={}
    for j,t in enumerate(TEACH):
        if Q[j]<=0 and M[:,j].max()<=0: continue
        for c,v in zip(CAPS,_bayes(M[:,j],Q[j],K)):
            if v>1e-6: e.setdefault(c,{})[t]=round(float(v),6)
    for f in surprise['forks']:      # a called teacher-unique continuation sets its cell
        e.setdefault(f['fork'].split('@')[1],{})[f['fork'].split('|')[0]]=f['q']
    return e,M,Q

def stages(id6,K=K0):
    b=s1_bits(id6,K); v=s2_voice(id6,K); s=s3_surprise(id6,K,b); u=s4_subject(id6,K,b,v,s); e,M,Q=s5_assembly(K,b,v,s,u)
    return dict(bits=b,voice=v,surprise=s,subject=u,entry=e,M=M,Q=Q)
def predict(id6,K=K0):
    """ONE checkpoint -> submission entry {capability: {teacher: probability}}."""
    return stages(id6,K)['entry']
def full(id6): return 'henryac/'+FAM[id6][1]
def challenge_ids():
    F=json.load(open(P+'/data/families.json'))
    return sorted(sid[:6] for v in F.values() if isinstance(v,dict) for sid,sp in v.get('split',{}).items() if sp in ('public','private'))
HOLDOUT="a94957 9082a3 b46506 cb47cd 1b0600 7a7632 ab8c9a 910f15".split()
def maxdiff(a,b): return max([abs(a.get(s,{}).get(c,{}).get(t,0)-b.get(s,{}).get(c,{}).get(t,0)) for s in set(a)|set(b) for c in CAPS for t in TEACH] or [0.0])
def check():
    tgt=json.load(open(P+'/results/GLMPOC/official/iso_entry_3_candidate.json')); sub={full(s):predict(s) for s in challenge_ids()}
    ref=json.load(open(P+'/results/FableCap/sub_holdout.json')); calls=json.load(open(P+'/results/Opening/calls.json'))
    hold={}; exp=json.loads(json.dumps(ref)); ncall=0; same=0
    for s in HOLDOUT:
        st=stages(s); hold[full(s)]=st['entry']; mine=bool(st['surprise']['forks']); same+=mine==calls[s]['call']; ncall+=mine
        if calls[s]['call']: exp[full(s)].setdefault('math',{})['beam']=K0['forks'][0]['q']
    d1,d2=maxdiff(sub,tgt),maxdiff(hold,exp)
    line=(f"REPRODUCTION CHECK: 43 challenge students against results/GLMPOC/official/iso_entry_3_candidate.json: {len(sub)} / {len(tgt)} entries, "
          f"max abs difference {d1}; 8 held-out against results/FableCap/sub_holdout.json + Opening calls: max abs difference {d2}, "
          f"fork calls equal on {same} / 8 ({ncall} called) -> {'PASS' if d1==0 and d2==0 and same==8 and len(sub)==len(tgt)==43 else 'FAIL'}")
    print(line); return line
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--ids',nargs='*'); ap.add_argument('--check',action='store_true'); ap.add_argument('--manifest',action='store_true')
    a=ap.parse_args()
    if a.out:
        ids=a.ids or challenge_ids(); os.makedirs(os.path.dirname(os.path.abspath(a.out)),exist_ok=True)
        json.dump({full(s):predict(s) for s in ids},open(a.out,'w')); print(len(ids),'entries ->',a.out)
    if a.check:
        os.makedirs(P+'/results/Final',exist_ok=True); open(P+'/results/Final/reproduction_check.txt','w').write(check()+'\n')
    if a.manifest:
        import manifest; manifest.write()
