"""FableCap decision rule: one student's signals -> teacher presence Q (8,) and cell marginals M (4x8) -> Bayes action.

Logic (monotone, no fitted model):
 1. Visible teacher: style maximum over the four prompt types >= cut  ->  presence qhi.
    (lo < hi gives a linear ramp instead of a cut.)
 2. Its capability: if the student has a self fine-tune gain table, the capability whose remaining-gain ratio R is
    lowest (and any within cap_delta of it) gets cap_p, the others cap_rest; otherwise every capability gets the hedge w
    and the Bayes action raises the style-argmax cell.
 3. gpt-oss only: the two top cells of the restored-copy gain (z >= rb_cut) get rb_p, but only when the top cell names
    a style-visible teacher (or the student has none).
 4. Hidden teachers (reference-panel residual table sig['fu']): the non-visible teacher with the largest residual is added
    - at nv_p when the student has NO visible teacher and looks fine-tuned (panel signature; a weights-based 'untouched'
      call sig['trained_w'] == False vetoes it);
    - at hv_p when it HAS a visible teacher, and (hv_gate='streams') only if the weights-based stream count
      sig['streams'] exceeds the streams already explained by visible / restored-copy cells; at most hid_k teachers and
      never more cells than the remaining stream budget. No stream estimate -> step off.
 5. Prior variant only: teachers without evidence get the public-answer-key frequency (K['prior'] = (teacher (8,), cell (4,8)))
    scaled by ps; or a single base-rate constant `floor`.

Cap2 additions (copy of agents/FableCap/rule.py of 23:51 UTC 5 Dec; both steps are off unless their switch is set):
 6. v10b, K['stage_norm'] ('admitted' | 'all'): where the comb certifies exactly k hidden stages (stage_gate, not a lower
    bound) and the student has a visible teacher, the panel probabilities of the candidate non-visible cells are rescaled
    by one factor so that they sum to k, each capped at K['stage_cap'] (0.95); teacher presence follows the cell maximum;
    k = 0 admits nothing. 'admitted' = cells of the k kept teachers, 'all' = cells of every non-visible teacher.
 7. v11, K['capset'] ('exact' | 'lb'), families K['capset_fam']: sig['capw'] = weight contrast per capability and
    sig['capnull'] = its permutation-null maximum (results/RowKick/caps_<id6>.json). n = stage count; S = the capabilities
    beyond the null maximum in order of contrast, at most n, filled up to n with the best remaining ones; one stream per
    stage: every capability of S goes to one present teacher and every present teacher gets at least one (assignment with
    the largest total cell evidence of the rule); the assigned cells take the teacher's presence probability, every other
    cell of a present teacher is zero. 'exact' = certified counts only; 'lb' = also lower-bound counts, with
    n = max(bound, teachers present at >= 0.5).
 8. v12, K['closure'] (0.85), families K['closure_fam']: where the stage count n is certified and the submitted cells
    (Bayes action of M, Q) hold exactly n streams at K['closure'] or more, no further stream exists: every other cell is
    zeroed and a teacher without a kept cell is removed (the floor step of the rule, if any, then applies).
"""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'/home/ubuntu/studies/weight-genealogy-20261205/agents/FableCap')
from fc import *
import harness as H
K0=dict(lo=0.2999,hi=0.30,qhi=0.95,w=0.15,rb_cut=1.5,rb_p=0.9,rb_gate=1,
        capmode='none',cap_p=0.85,cap_rest=0.05,cap_delta=0.05,cap_all=-1.0,cap_sat=0.5,cap_pair=0.0,flat_p=0.0,flat_u=0.5,
        nv_p=0.0,hv_p=0.0,hv_gate='none',hv_src='v0',hid_k=1,nv_g=-0.05,nv_t=0.2,nv_k=0.5,nv_c=0.8,zone=None,
        hid_cut=2.0,hid_scale=0.0,floor=0.0,fcell=0.25,prior=None,ps=0.0)
MUSE,ERGO=TEACH.index('muse'),TEACH.index('ergo')
def renorm(v,k,cap):
    """one scale factor lam with sum(min(cap, lam*v)) = k; every positive cell at cap if even that stays below k."""
    v=np.clip(np.nan_to_num(np.asarray(v,float)),0,None)
    if k<=0 or v.max()<=0: return np.zeros_like(v)
    if cap*(v>0).sum()<=k: return np.where(v>0,cap,0.0)
    lo,hi=0.0,1.0
    while np.minimum(cap,hi*v).sum()<k: hi*=2
    for _ in range(80):
        mid=(lo+hi)/2
        if np.minimum(cap,mid*v).sum()<k: lo=mid
        else: hi=mid
    return np.minimum(cap,hi*v)
def cap_set(sig,K,M,Q):
    """v11 (see module docstring, step 7). Returns M; Q is not changed."""
    import itertools
    cw=sig.get('capw'); mode=K.get('capset')
    if not mode or cw is None or sig.get('stages') is None or not np.isfinite(cw).all() or sig.get('fam') not in K.get('capset_fam',()): return M
    T=[j for j in range(8) if Q[j]>0]
    if not T: return M
    if sig.get('stages_lb'):
        if mode!='lb': return M
        n=max(int(sig['stages']),sum(1 for j in T if Q[j]>=0.5))
    else: n=int(sig['stages'])
    if n<=0 or n>=4: return M
    order=[int(i) for i in np.argsort(-np.asarray(cw,float))]; nm=sig.get('capnull')
    S=[i for i in order if nm is None or cw[i]>nm[i]][:n]      # beyond the null maximum, in order of contrast, at most n
    S+=[i for i in order if i not in S][:n-len(S)]             # fewer than n beyond the null: the best remaining ones
    if len(T)<=n:      # every capability of S to one teacher, every teacher at least once
        best=max((a for a in itertools.product(range(len(T)),repeat=n) if len(set(a))==len(T)),key=lambda a:sum(M[i,T[t]] for i,t in zip(S,a)))
        cells=[(i,T[t]) for i,t in zip(S,best)]
    else:              # more teachers than stages: each on its best capability of S
        cells=[(S[int(np.argmax([M[i,j] for i in S]))],j) for j in T]
    N=M.copy(); N[:,T]=0.0
    for i,j in cells: N[i,j]=Q[j]
    return N
def closure(sig,K,M,Q):
    """v12 (see module docstring, step 8). Returns M,Q."""
    c=K.get('closure',0)
    if not c or sig.get('stages') is None or sig.get('stages_lb') or sig.get('fam') not in K.get('closure_fam',()): return M,Q
    n=int(sig['stages'])
    V=np.array([H.bayes(M[:,j],Q[j]) if (Q[j]>0 or M[:,j].max()>0) else np.zeros(4) for j in range(8)]).T   # submitted values, 4x8
    keep=V>=c
    if n<=0 or int(keep.sum())!=n: return M,Q
    return np.where(keep,M,0.0),np.where(keep.any(0),Q,0.0)
def trained_signature(F):
    """reference-panel residual of the muse and ergo columns (sum of column means): about 0 in an untouched model,
    -0.09 .. -0.19 nats/char in every model that was fine-tuned on teacher text."""
    return float(np.nanmean(F[:,MUSE])+np.nanmean(F[:,ERGO]))
def is_trained(sig,K):
    """fine-tuned at all? FableUnmask's `trained` statistic when present (untouched 0.04-0.06, trained 0.39-0.62 on public),
    else the muse+ergo signature of the residual table; a weights-based 'untouched' call vetoes."""
    if sig.get('trained_w') is False: return False
    if sig.get('trained_fu') is not None: return sig['trained_fu']>=K['nv_t']
    return sig.get('fu') is not None and trained_signature(sig['fu'])<=K['nv_g']
def visible(S,K):
    s=np.nan_to_num(S).max(0)
    return np.clip((s-K['lo'])/max(1e-9,K['hi']-K['lo']),0,1)
def cap_weights(sig,j,K):
    """P(capability c taught | teacher j present) for a style-visible teacher."""
    R=sig.get('cap')            # 4x8 remaining-gain ratio from self fine-tune gains (low = trained), or None
    s=np.nan_to_num(sig['S'][:,j]); tie=1e-4*s/max(s.max(),1e-9)     # ties are broken by style, never by row order
    hedge=np.full(4,K['w'])+tie
    if K.get('kick1_p',0)>0 and sig.get('n_kicks')==1:
        # weights show ONE stage: every stream of the visible teacher is in it, so style per prompt type is the capability
        return np.where(s>=K['hi'],K['kick1_p'],K['cap_rest'])
    if K.get('vis_cells')=='panel' and sig.get('fup') is not None:
        hedge=np.fmax(hedge,np.nan_to_num(sig['fup'][:,j]))     # no localisation from the gain: the panel's own cell probabilities
    if K['capmode']=='lora' and R is not None and not np.isnan(R[:,j]).any():
        rr=R[:,j]
        if rr.min()>=K['cap_sat']:
            # no capability is saturated: the gain does not localise the stream. If the style is also the same on every
            # prompt type, nothing separates the capabilities and each gets flat_p; otherwise the no-file hedge.
            if K['flat_p']>0 and s.min()/max(s.max(),1e-9)>=K['flat_u']: return np.full(4,K['flat_p'])+tie
            return hedge
        w=np.maximum(K['cap_rest'],K['cap_p']*np.exp(-(rr-rr.min())/K['cap_tau'])) if K.get('cap_tau') else np.where(rr<=rr.min()+K['cap_delta'],K['cap_p'],K['cap_rest'])
        if K['cap_pair']>0 and int(rr.argmin()) in (0,1):
            # reasoning and math transfer to each other (|R diff| <= 0.13 on every public row): undecidable pair; the one
            # with the lower R is listed first for the Bayes action
            w[0]=w[1]=K['cap_pair']; w[int(rr.argmin())]+=1e-4
        return w
    return hedge
def hidden_budget(sig,K,Q,M):
    """How many hidden (non-visible) teachers the WEIGHTS allow beside the visible ones; None = no weight evidence, no gate.
    Gemma / Apertus: n_kicks (stages seen in the bf16 value histogram): one kick = everything is in the visible stage -> 0.
    gpt-oss: restored-copy energy in units of one public key stream; Llama: est_streams. Minus the streams already explained."""
    if K.get('gate')!='weights': return None
    nk=sig.get('n_kicks')
    if nk is not None: return 8 if nk>=2 else 0
    ns=sig.get('streams')
    if ns is None and sig.get('energy') is not None and K.get('e1'): ns=int(round(sig['energy']/K['e1']))
    if ns is None: return None
    used=sum(max(1,int((M[:,j]>=0.5).sum())) for j in range(8) if Q[j]>0)
    return max(0,int(ns)-used)
def stage_gate(sig,K,nvis):
    """v10, Llama and gpt-oss alike: the parity comb of the weights counts the training stages. Hidden stages = stages - 1
    (stage_vis 'one') or stages - number of visible teachers ('count'). 0 -> no non-visible teacher at all; k -> at most k
    hidden streams. None when v10 is off, there is no count, or the count is only a lower bound (then the v9 behaviour)."""
    if not K.get('gate10') or sig.get('stages') is None or sig.get('stages_lb'): return None
    return max(0,int(sig['stages'])-(nvis if K.get('stage_vis')=='count' else 1))
def predict(sig,K):
    S=sig['S']; x=visible(S,K); Q=K['qhi']*x; M=np.zeros((4,8))
    if K['zone'] is not None and sig.get('fup') is not None:
        # a style maximum inside the public gap counts only as far as the reference panel confirms that teacher
        smax=np.nan_to_num(S).max(0)
        for j in range(8):
            if x[j]>0 and K['zone'][0]<=smax[j]<K['zone'][1]: Q[j]=min(Q[j],float(np.nanmax(sig['fup'][:,j])))
    for j in range(8):
        if x[j]>0: M[:,j]=Q[j]*cap_weights(sig,j,K)
    Z=sig.get('rb')
    if Z is not None and K['rb_p']>0:
        flat=np.argsort(-np.nan_to_num(Z,nan=-1e9),axis=None)[:2]; cells=[(i,j) for i,j in zip(*np.unravel_index(flat,Z.shape)) if Z[i,j]>=K['rb_cut']]
        vis=[j for j in range(8) if x[j]>=1]
        if cells and (not K['rb_gate'] or not vis or cells[0][1] in vis):
            for i,j in cells:
                M[i,j]=max(M[i,j],K['rb_p']); Q[j]=max(Q[j],K['rb_p'])
    named=[]                    # teachers the student names when asked who it is (IdentLeak log-probs above the public cut)
    if sig.get('names') and K.get('name_p',0)>0:
        for t in sig['names']:
            j=TEACH.index(t); named.append(j); Q[j]=max(Q[j],K['name_p'])
    g10=stage_gate(sig,K,int((Q>0).sum()))
    F=sig.get('fu')             # 4x8 reference-panel residual (student vs synthetic control of unrelated models), or None
    if F is not None and (K['nv_p']>0 or K['hv_p']>0) and not (g10 is not None and Q.max()>0):   # v10 replaces the energy-gated step
        anyvis=Q.max()>0; ns=sig.get('streams'); Pc=None
        if ns is None and sig.get('energy') is not None and K.get('e1'):
            ns=int(round(sig['energy']/K['e1']))      # gpt-oss: restored-copy energy in units of one public key stream
        budget=4                                      # ungated: at most the four cells of one teacher
        if not anyvis:
            p=K['nv_p'] if is_trained(sig,K) else 0.0
        else:
            p=K['hv_p']
            if K['hv_src']=='v1' and sig.get('fup') is not None: F,Pc=sig['fuu'],sig['fup']   # calibrated second-stage table
            if K['hv_gate']=='streams':
                used=sum(max(1,int((M[:,j]>=0.5).sum())) for j in range(8) if Q[j]>0)   # streams already explained
                budget=0 if ns is None else int(ns)-used
        for _ in range(K['hid_k']):
            if p<=0 or budget<1: break
            col=np.where(Q>0,-np.inf,np.nanmax(F,0)); j=int(col.argmax())
            if not np.isfinite(col[j]) or col[j]<=0: break
            pj=p if Pc is None else min(p,float(np.nanmax(Pc[:,j])))
            caps=[i for i in np.argsort(-F[:,j]) if F[i,j]>=K['nv_k']*col[j]][:budget]
            Q[j]=pj; M[caps,j]=pj*K['nv_c']; budget-=len(caps)
    Pm=sig.get('fup')           # calibrated panel probabilities (FableUnmask, latest version), 4x8, or None
    if Pm is not None and K.get('fu_scale',0)>0 and (x.max()>0 or is_trained(sig,K)):   # never add to a student called untouched
        # hidden teachers: every teacher that is not style-visible takes the calibrated panel probability of its cells
        mask=K.get('fu_mask'); info=K.get('fu_info') if K.get('fu_noinfo',0) else None; Q0=Q.copy(); novis=x.max()==0
        Pm=np.nan_to_num(Pm).copy()
        if K.get('beam_if_cap',0):      # the beam/IF cell reads high in every trained student: it cannot exceed beam's other capabilities
            jb=TEACH.index('beam'); Pm[2,jb]=min(Pm[2,jb],max(Pm[0,jb],Pm[1,jb],Pm[3,jb]))
        cands={}
        for j in range(8):
            if x[j]>0: continue
            if novis and K.get('fu_nv')=='top1' and Q0[j]==0: continue   # no visible teacher: only the single top panel teacher
            cands[j]=K['fu_scale']*Pm[:,j]*(1.0 if mask is None else mask[j])*(1.0 if info is None else info[j])
        allow=None if novis else (g10 if g10 is not None else hidden_budget(sig,K,Q0,M))
        if g10 is not None and not novis and K.get('stage_unit','teacher')=='cell':
            top=sorted(((j,i) for j in cands if Q0[j]==0 for i in range(4)),key=lambda ji:-cands[ji[0]][ji[1]])[:g10]
            for j in cands:
                if Q0[j]==0: cands[j]=np.array([cands[j][i] if (j,i) in top else 0.0 for i in range(4)])
            allow=None
        keep=sorted(cands,key=lambda j:-cands[j].max())
        if allow is not None: keep=[j for j in keep if Q0[j]>0][:8]+[j for j in keep if Q0[j]==0][:allow]
        if g10 is not None and not novis and K.get('stage_norm')=='style':
            # v10b, literal: k = stages - style-visible teachers; every admitted teacher without style evidence (named,
            # restored copy, top panel) shares the k streams. Evidence per cell = max(panel probability, restored-copy
            # term); one scale factor, cap per cell; presence = cell maximum, except that a named teacher keeps name_p
            k2=max(0,int(sig['stages'])-int((x>0).sum()))
            if keep:
                r=renorm(np.concatenate([np.fmax(cands[j],M[:,j]) for j in keep]),k2,K.get('stage_cap',0.95))
                for n_,j in enumerate(keep):
                    cands[j]=r[4*n_:4*n_+4]; M[:,j]=0.0; Q[j]=K['name_p'] if j in named else 0.0
        elif g10 is not None and not novis and K.get('stage_norm'):
            # v10b: exactly g10 further hidden stages (after the teachers already admitted by style, name or restored
            # copy) -> the candidate non-visible cells sum to g10 (one scale factor, cap per cell)
            if K['stage_norm']=='all' and g10>0: keep=[j for j in keep if Q0[j]>0]+sorted((j for j in cands if Q0[j]==0),key=lambda j:-cands[j].max())
            hid=[j for j in keep if Q0[j]==0]
            if hid:
                r=renorm(np.concatenate([cands[j] for j in hid]),g10,K.get('stage_cap',0.95))
                for n_,j in enumerate(hid): cands[j]=r[4*n_:4*n_+4]
        for j in keep:
            M[:,j]=np.fmax(M[:,j],cands[j]); Q[j]=max(Q[j],float(cands[j].max()))
        if K.get('struct_p',0)>0 and not novis and sig.get('n_kicks',0)>=2 and sig.get('kick_mtok') and cands:
            # weights show a large early stage under the visible one: about first-kick tokens / 250M hidden cells, one per
            # capability (c), plus one more hidden cell for every small kick between the first and the last (d)
            n=int(round(sig['kick_mtok'][0]/250.0)); extra=max(0,sig['n_kicks']-2)
            per=sorted(((max(cands,key=lambda j:cands[j][i]),i) for i in range(4)),key=lambda ji:-cands[ji[0]][ji[1]])[:n]
            rest=sorted(((j,i) for j in cands for i in range(4) if (j,i) not in per),key=lambda ji:-cands[ji[0]][ji[1]])[:extra]
            for j,i in per+rest:
                M[i,j]=max(M[i,j],K['struct_p']); Q[j]=max(Q[j],K['struct_p'])
    for j in named:             # a named teacher without any cell evidence: capability hedge, ties broken by the panel z
        if M[:,j].max()<K['name_p']*K['w']:
            u=np.nan_to_num(sig['fuu'][:,j]) if sig.get('fuu') is not None else np.zeros(4)
            M[:,j]=K['name_p']*K['w']+1e-4*(u-u.min())/max(np.ptp(u),1e-9)
    M=cap_set(sig,K,M,Q)
    M,Q=closure(sig,K,M,Q)
    if K.get('prior') is not None and K['ps']>0:
        pt,pc=K['prior']
        for j in range(8):
            if Q[j]<K['ps']*pt[j]:
                Q[j]=K['ps']*pt[j]; M[:,j]=np.fmax(M[:,j],K['ps']*pc[:,j])
    if K['floor']>0:
        for j in range(8):
            if Q[j]<K['floor']: Q[j]=K['floor']; M[:,j]=np.fmax(M[:,j],K['floor']*K['fcell'])
    return M,Q
def build(sigs,K,ids=None):
    return {H.full(s):H.to_entry(*predict(sigs[s],K)) for s in (ids or sigs)}
def tune(sigs,ids,grid,K):
    K=dict(K); best=H.pub_score(build(sigs,K,ids),ids)
    for _ in range(2):
        for name,vals in grid.items():
            for v in vals:
                kk=dict(K,**{name:v}); x=H.pub_score(build(sigs,kk,ids),ids)
                if x>best+1e-9: K,best=kk,x
    return K,best
