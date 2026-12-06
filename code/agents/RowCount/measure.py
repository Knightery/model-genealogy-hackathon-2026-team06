"""Node census. No reference doses are read. Run after simulation.py, before ratios.py.

Known phases use stages_best's run labels; for '?' choose the lower absolute
spacing-stratified held-out flip error. All choices and their counterfactuals
are recorded. Reuse prior numeric/bit census as an alignment check only.

Reproduce with an authorized GPU claim, mirroring the local agents/RowCount
and results/RowCount scripts to the same paths under /home/team06/wg as in
ACCESS.md. On the node (after source /home/team06/wg/env.sh) run:
  cd /home/team06/wg
  export PYTHONPATH=$PWD/agents/RowCount:$PWD/results/RowCount:$PYTHONPATH
  export CUDA_VISIBLE_DEVICES=<claimed-device> OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
  python results/RowCount/simulation.py && python agents/RowCount/measure.py
Pull results/RowCount/{*.npz,*.json} to the local study. From the study root
with the project .venv run ratios.py then calibrate.py (both in agents/RowCount;
set OPENBLAS_NUM_THREADS=1). For the finite-count check mirror per_stage.csv to
the node and run python results/RowCount/simulation.py --small-events there.
No hashes or non-challenge intermediates are features in either tier.
"""
import json
import numpy as np
import torch
from matrices import CHAINS, matrix, ROOT, OUT
from rowcount import as_float, cell_codes, estimate, invert, pflip, widths
from simulation import store, master

PHASES={'L70':['restart','restart','restart'],'A9':['restart',None,None,'restart'],
        'O21':['restart',None,None,'restart','continue']}


def ulp_summary(d,h):
    z=d/h
    return [float((z==v).mean()) for v in (0,-1,1,-2,2)]+[float((~np.isin(z,[0,-1,1,-2,2])).mean())]


def diagnostic(a,b,ids):
    """Independent columns: fit on even, predict odd; do not optimize to stage totals."""
    rng=np.random.default_rng(17171); result={}
    for phase in ('restart','continue'):
        counts=np.zeros(256); pred=np.zeros(256); actual=np.zeros(256); n=0; m2=np.zeros(2); ulp=np.zeros((2,6)); imbalance=0; signs=0
        for sub in np.array_split(ids,16):
            x=np.asarray(a[sub]); y=np.asarray(b[sub]); sig=np.sqrt(estimate(x[:,::2],y[:,::2],phase,intervals=False))
            # A fully changed fitting half would right-censor this individual prediction.
            keep=np.isfinite(sig); sig=sig[keep,None]; w=x[keep,1::2]; z=y[keep,1::2]; c=cell_codes(w)
            obs=as_float(z)-as_float(w); h=2*widths(c)[1]; p=pflip(c,sig,phase); e=(c//2).ravel().astype(int)
            counts+=np.bincount(e,minlength=256); pred+=np.bincount(e,p.ravel(),minlength=256)
            actual+=np.bincount(e,(obs!=0).ravel(),minlength=256)
            gen=as_float(store(master(w,phase,rng)+rng.normal(size=w.shape)*sig))-as_float(w)
            for j,d in enumerate([obs,gen]):
                m2[j]+=(d.astype(float)**2).sum(); ulp[j]+=np.array(ulp_summary(d,h))*d.size
            n+=obs.size; imbalance+=np.sign(obs).sum(dtype=float); signs+=(obs!=0).sum()
        valid=counts>0
        result[phase]=dict(used_coordinates=n,heldout_exponent_flip_MAE=float(abs(actual-pred).sum()/n),
           exponent= np.flatnonzero(valid).tolist(),n_by_exp=counts[valid].astype(int).tolist(),
           observed_flip_rate=(actual[valid]/counts[valid]).tolist(),predicted_flip_rate=(pred[valid]/counts[valid]).tolist(),
           observed_and_replay_energy=(m2/n).tolist(),observed_and_replay_ulp=(ulp/n).tolist(),
           observed_sign_imbalance=float(imbalance/max(signs,1)))
    return result


def words_to_gpu(x):
    return torch.from_numpy(np.array(x,copy=True).view(np.int16)).to('cuda')


def census(fam,par,child,a,b,prior,phase0):
    key=f'{fam}:in:{par}>{child}'; ref=prior[key+':nch']; l2=prior[key+':l2']
    rng=np.random.default_rng(25803); ids=np.sort(rng.choice(np.flatnonzero(ref),1024,replace=False))
    diag=diagnostic(a,b,ids); selected=phase0 or min(diag,key=lambda x:diag[x]['heldout_exponent_flip_MAE']); alt='restart' if selected=='continue' else 'continue'
    vs,d=a.shape; dest={k:np.empty(vs,np.float32) for k in ('energy','lo','hi','alternate','fine_m2','stored_m2')}; counts=np.empty(vs,np.int32)
    mismatch=signedzero=0; maxerr=0.
    for i in range(0,vs,1024):
        sl=slice(i,i+1024); wa,wb=map(words_to_gpu,(a[sl],b[sl])); x=wa.view(torch.bfloat16).float(); y=wb.view(torch.bfloat16).float()
        e=(wa.int()>>7)&255; c=2*e+((e>1)&((wa&127)==0)); n=len(x); dsq=(y-x).square()
        if not torch.isfinite(dsq).all(): raise ValueError('nonfinite checkpoint difference')
        h=torch.zeros((n,512),device='cuda',dtype=torch.int32)
        h.scatter_add_(1,c.long(),torch.ones_like(c)); h=h.cpu().numpy()
        flips=(x!=y).sum(1).cpu().numpy(); raw=(wa!=wb).sum(1).cpu().numpy()
        signedzero+=int((raw-flips).sum()); mismatch+=int((ref[sl]!=(flips if par=='base' else raw)).sum())
        dest['stored_m2'][sl]=dsq.mean(1).cpu().numpy(); maxerr=max(maxerr,float(np.max(abs(np.sqrt(dest['stored_m2'][sl]*d)-l2[sl])/(1.e-20+l2[sl]))))
        # Fine-grid, non-Gaussian sensitivity: empirical energy of lowest-|w| 1/16 per row.
        ix=x.abs().topk(d//16,largest=False,sorted=False).indices
        dest['fine_m2'][sl]=dsq.gather(1,ix).mean(1).cpu().numpy(); counts[sl]=flips
        for name,z in zip(('energy','lo','hi'),invert(h,flips,selected)):
            dest[name][sl]=z
        dest['alternate'][sl]=invert(h,flips,alt,intervals=False)
    if mismatch or maxerr>2e-4: raise ValueError(('alignment check failed',key,mismatch,maxerr))
    if not np.isfinite(dest['energy']).all(): raise ValueError(('censored energy totals',key))
    dest['nch']=counts
    np.savez_compressed(OUT/(fam+'_'+child+'.npz'),**dest)
    head=counts/d>.95
    return dict(family=fam,parent=par,child=child,V=vs,D=d,phase_rule='prior run label' if phase0 else 'minimum held-out exponent MAE',phase=selected,
         coordinates=vs*d,active_rows=int((counts>0).sum()),reference_count_mismatches=mismatch,reference_L2_maxrel=maxerr,
         signed_zero_only=signedzero,high_flip_rows=int(head.sum()),high_flip_energy_share=float(dest['energy'][head].sum(dtype=float)/dest['energy'].sum(dtype=float)),
         top_1pct_energy_share=float(np.sort(dest['energy'])[-(vs//100):].sum(dtype=float)/dest['energy'].sum(dtype=float)),
         diagnostic_sample='1024 uniform detected rows; even columns fit, odd held out; seed 25803. ULP bins [0,-1,+1,-2,+2,other] use exact noninteger differences.',diagnostic=diag)


def run():
    stats=[]
    with np.load(ROOT/'results/Main/base_rows.npz') as bases,np.load(ROOT/'results/Main/small_rows.npz') as prior:
        for fam,chain in CHAINS.items():
            for i,(p,c) in enumerate(zip(chain,chain[1:])):
                print('EDGE',fam,p,c,flush=True); a,b=matrix(fam,p),matrix(fam,c)
                stats.append(census(fam,p,c,a,b,bases if p=='base' else prior,PHASES[fam][i])); del a,b
    # Identical-word null plus tied-output negative control on one actual G12 hub edge.
    a,b=matrix('G12','1332fa'),matrix('G12','c6777c'); active=0; full=0; flips=0; shape=a.shape
    for i in range(0,len(a),1024):
        x,y=[words_to_gpu(v[i:i+1024]).view(torch.bfloat16) for v in (a,b)]; nch=(x!=y).sum(1)
        active+=int((nch>0).sum()); full+=int((nch==shape[1]).sum()); flips+=int(nch.sum())
    tied=dict(edge='G12:1332fa>c6777c',shape=list(shape),active_rows=active,all_changed_rows=full,changed_elements=flips)
    (OUT/'diagnostics.json').write_text(json.dumps(dict(edges=stats,tied=tied),indent=2,allow_nan=False)+'\n'); print('CENSUS DONE',flush=True)

if __name__=='__main__': run()
