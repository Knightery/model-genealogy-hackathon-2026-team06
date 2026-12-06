"""Sample native 32-coordinate expert blocks at every layer. extract: ONE student, labels blind.
A separate validate command opens a true public-release sample *only after* predictions are frozen.
compare consumes summaries (no weight tensors) for a diagnostic public-pair comparison, not inference.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from expert_replay import PUB, Snapshot, LO, HI, native_blocks, f32
from native_block import decode

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/ThinkWeight'; SEED=232409; TILES=8
COLUMNS=('coordinates','blocks','anchored_blocks','unique_scale_blocks','off_scalar','unambiguous_off_scalar','trusted_off_scalar',
         'unambiguous_all','trusted_all','changed_by_restore','restored_zero_nonzero','r2','w2','q2')


def tile_stats(w):
    # Files are [expert,input,output]. At fixed output 32 adjacent input weights share *one* scale.
    w=np.ascontiguousarray(w.T); q,trust,unamb,nwin,peak=decode(w)
    mag=w&0x7fff; off=(LO[mag]>HI[mag]); x=f32(w).astype(float); y=f32(q).astype(float); r=x-y
    return np.array([w.size,len(w),np.sum(peak>=4),np.sum(nwin==1),off.sum(),np.sum(unamb&off),np.sum(trust&off),
        np.sum(unamb),np.sum(trust),np.sum(r!=0),np.sum((r!=0)&(y==0)),np.sum(r*r),np.sum(x*x),np.sum(y*y)]),q,w,trust


def summary(tot):
    a=dict(zip(COLUMNS,tot)); n=a['coordinates'];b=a['blocks'];o=a['off_scalar']
    return dict(**{k:int(a[k]) for k in COLUMNS[:-3]},frac_off=o/n,frac_unamb_off=a['unambiguous_off_scalar']/o if o else None,
      frac_trust_off=a['trusted_off_scalar']/o if o else None,frac_unique_scale=a['unique_scale_blocks']/b,
      mse=a['r2']/n,relative_norm=np.sqrt(a['r2']/a['w2']),relative_to_grid=np.sqrt(a['r2']/a['q2']))


def extract(id,hub):
    path,=hub.glob('models--henryac--'+PUB[id]+'/snapshots/*'); snap=Snapshot(path)
    rng=np.random.default_rng(SEED);stats=np.zeros((24,2,32,TILES,len(COLUMNS)));loc=[];W=[];Q=[];T=[]
    for l in range(24):
        for p in range(2):
            width=45*(1+p)
            for e in range(32):
                for t,pos in enumerate(rng.choice(90*width,size=TILES,replace=False)):
                    i,j=divmod(int(pos),width); addr=(l,p,e,i,j); val,q,w,trust=tile_stats(snap.tile(addr));stats[l,p,e,t]=val
                    if t==0:loc.append(addr);W.append(w);Q.append(q);T.append(trust)
    OUT.mkdir(exist_ok=True,parents=True); pre=OUT/f'block_grid_{id}'
    np.savez_compressed(str(pre)+'.npz',stats=stats,columns=COLUMNS,seed=SEED)
    np.savez_compressed(str(pre)+'_frozen.npz',loc=loc,w=W,q=Q,trust=T,axes='tile,output,input')
    weighted=(stats*np.array([1,2])[None,:,None,None,None]).sum(axis=(0,1,2,3));raw=stats.sum((0,1,2,3))
    out=dict(id=id,seed=SEED,tiles_per_expert_projection=TILES,raw=summary(raw),
             shape_weighted=dict(relative_norm=float(np.sqrt(weighted[-3]/weighted[-2])),mse=float(weighted[-3]/weighted[0])),
             per_layer=[summary(stats[l].sum(axis=(0,1,2))) for l in range(24)])
    (Path(str(pre)+'.json')).write_text(json.dumps(out,indent=1,allow_nan=False)+'\n'); print(id,out['raw'],out['shape_weighted'],flush=True)


def validate(id,reference):
    path=OUT/f'block_grid_{id}_frozen.npz'; snap=Snapshot(reference)
    with np.load(path) as a:loc,w,q,tr=(a[k] for k in ('loc','w','q','trust'))
    b=np.stack([snap.tile(i).T for i in loc]);native_blocks(b.transpose(0,2,1))
    x,y,z=(f32(t).astype('f8') for t in (w,q,b));r=x-y;d=x-z;active=r!=0
    # Numeric exactness and raw BF16 word exactness differ at signed zero. No inferred sign for zero.
    wrong=(y!=z);pres=(y==z)&active; da=np.sum(d*d);dr=np.sum(r*r);dot=np.sum(d*r)
    placebo=0.; denom_select=0
    # Randomly reassign signed residuals within each native expert/tile and starting |code|;
    # exact expected dot product under that restricted row-wise permutation, not coordinate iid.
    for i in range(len(w)):
        mag=q[i]&0x7fff; mask=active[i]
        for k in np.unique(mag[mask]):
            use=mask&(mag==k);placebo+=r[i][use].sum()*d[i][use].mean();denom_select+=use.sum()
    assert denom_select==active.sum()
    out=dict(id=id,sampled_coordinates=int(w.size),sampled_blocks=int(w.size//32),changed_predictions=int(active.sum()),
             numeric_correct_active=int(pres.sum()),bit_correct_active=int(((q==b)&active).sum()),
             active_precision=float(pres.sum()/active.sum()),changed_true=int((d!=0).sum()),
             correct_all=int((~wrong).sum()),crossed_zero_unresolvable_sign=int(((y==0)&(z==0)&(q!=b)&active).sum()),
             cosine_full=float(dot/np.sqrt(da*dr)),capture_full=float((2*dot-dr)/da),permuted_cosine_full=float(placebo/np.sqrt(da*dr)),
             active_correct_sign=int((np.sign(d[active])==np.sign(r[active])).sum()),
             decoded_norm=float(np.sqrt(dr)),true_norm=float(np.sqrt(da)))
    (OUT/f'block_grid_{id}_validate.json').write_text(json.dumps(out,indent=1)+'\n');print(out,flush=True)
    # Small numeric holdout subset solely for an independent recount. Never read by extract or the scorer.
    np.savez_compressed(OUT/'block_grid_public_truth.npz',loc=loc,b=b)


def compare():
    panels=[]
    for id in ('5ea7dc','397bf0'):
        with np.load(OUT/f'block_grid_{id}.npz') as a:
            if tuple(a['columns'])!=COLUMNS:raise ValueError('column mismatch')
            panels.append(a['stats'])
    arr=np.stack(panels); weights=np.array([1,2])[None,None,:,None,None]; r2=(arr[...,COLUMNS.index('r2')]*weights).sum(2);w2=(arr[...,COLUMNS.index('w2')]*weights).sum(2)
    # r2,w2 shape endpoint x layer x expert x tile. Same sampled addresses; estimate per-coordinate
    # quantities over equal layer/expert populations, weighting gate_up by its 2x coordinate count.
    per=r2.mean(3)/(3*32*64); dif=per[1]-per[0]; odd=(r2[1,:,:,1::2]-r2[0,:,:,1::2]).mean(2);even=(r2[1,:,:,::2]-r2[0,:,:,::2]).mean(2)
    def rho(a,b):
        if np.ptp(a)==0 or np.ptp(b)==0:return None
        return float(spearmanr(a.ravel(),b.ravel()).statistic)
    layer_center=lambda a:a-a.mean(1,keepdims=True)
    rng=np.random.default_rng(SEED+1); boots=[]
    for _ in range(999):
        ix=rng.integers(TILES,size=(24,32,TILES)); aa=[np.take_along_axis(v,ix,axis=2).sum() for v in r2];boots.append(aa[1]/aa[0])
    out=dict(order=['5ea7dc','397bf0'],metric='MSE r^2 per expert coordinate, sampling gate_up at 2x the down weight in summaries',
            energy_ratio=float(per[1].sum()/per[0].sum()),sampling_only_paired_bootstrap_ratio95=np.quantile(boots,[.025,.975]).tolist(),
            relative_norms=np.sqrt(r2.sum(axis=(1,2,3))/w2.sum(axis=(1,2,3))).tolist(),
            rho_endpoint_profiles=rho(per[0],per[1]),within_layer_profile_rho=rho(layer_center(per[0]),layer_center(per[1])),
            delta_split_half_rho=rho(odd,even),delta_within_layer_split_half_rho=rho(layer_center(odd),layer_center(even)),
            cells_increased=int((dif>0).sum()),n_cells=int(dif.size),layers_increased=int((dif.mean(1)>0).sum()),
            per_expert_layer_mse={i:p.tolist() for i,p in zip(('5ea7dc','397bf0'),per)},per_layer_ratio=(per[1].sum(1)/np.maximum(1e-300,per[0].sum(1))).tolist())
    (OUT/'block_grid_comparison.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n');print({k:v for k,v in out.items() if k!='per_expert_layer_mse'})


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    e=sub.add_parser('extract');e.add_argument('--student',choices=PUB,required=True);e.add_argument('--hub',type=Path,default=Path('/var/cache/genealogy-hackathon/hub'))
    v=sub.add_parser('validate');v.add_argument('--student',choices=PUB,required=True);v.add_argument('--reference',type=Path,required=True)
    sub.add_parser('compare'); args=p.parse_args()
    if args.cmd=='extract':extract(args.student,args.hub)
    elif args.cmd=='validate':validate(args.student,args.reference)
    else: compare()

if __name__=='__main__':main()
