"""Offline BF16 row probes. Each extract reads one snapshot; labels/differences NEVER loaded.

extract --family O21 --id 5ea7dc ; simulate . CPU only, including on the GPU node.
Output fold_score is a signed held-out coherence score, not a probability or a count.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import struct

import numpy as np
from sklearn.metrics import roc_auc_score

from lexical import ROOT, lexinfo

OUT = ROOT/'results/ThinkWeight'
LO, HI, SEED = -24, -2, 91357
E = np.arange(LO,HI+1)


def bits(x):
    """Binary32 -> BF16 with round to nearest, ties to even. Finite inputs only."""
    a=np.asarray(x,dtype='<f4').view('<u4')
    return ((a+np.uint32(32767)+((a>>16)&1))>>16).astype('<u2')


def floats(b):
    return (np.asarray(b,dtype='<u4')<<16).view('<f4')


def raw_tensors(snapshot):
    """Read local headers only. Works with single-tensor and packed Gemma control shards."""
    found={}
    for f in sorted(snapshot.glob('*.safetensors')):
        with f.open('rb') as h:
            size=struct.unpack('<Q',h.read(8))[0]; header=json.loads(h.read(size))
        for name,entry in header.items():
            if name=='__metadata__' or len(entry['shape'])!=2 or entry['shape'][0]<100000:
                continue
            tag=next((tag for tag in ('embed_tokens.weight','lm_head.weight') if name.endswith(tag)),None)
            if not tag or 'vision' in name or 'audio' in name: continue
            if tag in found or entry['dtype']!='BF16': raise ValueError((name,entry))
            found[tag]=np.memmap(f,dtype='<u2',offset=8+size+entry['data_offsets'][0],shape=tuple(entry['shape']),mode='r')
    if 'embed_tokens.weight' not in found: raise ValueError(f'no text embeddings in {snapshot}')
    return found


def mounted_snapshot(prefix):
    # wg supplies cache locations only. No remote fetch, key file, tree or digest lookup.
    import wg
    repos=set(); paths=[]
    for hub in wg.HUB_DIRS:
        for repo in Path(hub).glob('models--henryac--'+prefix+'*'):
            for s in (repo/'snapshots').glob('*'):
                if s.is_dir(): paths.append(s);repos.add(repo.name)
    if len(repos)!=1 or len(paths)!=1: raise ValueError(f'expected exactly one mounted snapshot for {prefix}: {paths}; use --snapshot')
    return paths[0]


def calibration(raw, cols):
    """Cosine means in each power-of-two mantissa block, conditional on sign and exponent.
    Use design columns only, never validation columns, labels, or other checkpoints.
    """
    rows=np.random.default_rng(SEED+1).choice(len(raw),min(len(raw),2048),replace=False)
    hist=np.zeros(65536,np.int64)
    for group in np.array_split(np.sort(rows),max(1,(len(rows)+63)//64)):
        hist+=np.bincount(raw[group][:,cols].ravel(),minlength=65536)
    words=np.arange(65536); m=(words&127); lut={}
    for k in range(2,8):
        period=2**(k-1)
        for h in (1,2):
            if h>=period: continue
            c=np.cos((2*np.pi*h/period)*(m%period))
            center=(c*hist).reshape(-1,period).sum(1)/(hist.reshape(-1,period).sum(1)+32)
            lut[k,h]=(c-np.repeat(center,period)).astype('f4')
    return lut


def half_z(raw,lut):
    """Cos(2*pi*h*b/g) for 2^e<=q<2^(e+1), b binade=e-k; control marginal bias."""
    b=np.ascontiguousarray(raw); rows=len(b)
    first=LO-7; last=HI-2; buckets=last-first+3
    ex=((b>>7)&255).astype(np.int32)-127
    idx=np.clip(ex-first+1,0,buckets-1)+np.arange(rows,dtype=np.int32)[:,None]*buckets
    idx=idx.ravel(); flat=b.ravel(); size=rows*buckets
    cnt=np.bincount(idx,minlength=size).reshape(rows,buckets)
    num=np.zeros((rows,len(E),2)); var=np.zeros_like(num); den=np.zeros_like(num)
    for (k,h),tab in lut.items():
        offs=LO-k-first+1; bins=slice(offs,offs+len(E)); n=cnt[:,bins]
        sm=np.bincount(idx,weights=tab[flat],minlength=size).reshape(rows,buckets)
        num[:,:,h-1]+=sm[:,bins]; den[:,:,h-1]+=n
        var[:,:,h-1]+=n*(1 if 2*h==2**(k-1) else .5)
    return (num/np.sqrt(np.maximum(1,var))).astype('f4'), den


def get_folds(raw,groups,chunk):
    V,d=raw.shape; rng=np.random.default_rng(SEED)
    design=np.zeros(d,bool); design[rng.permutation(d)[:d//2]]=True
    lut=calibration(raw,design)
    pick=np.zeros(V,int); valid=np.zeros(V,bool); sg=np.ones(V); rms=np.zeros(V)
    testing=np.zeros((V,len(E)*2),dtype=np.float32)
    for start in range(0,V,chunk):
        sl=slice(start,min(start+chunk,V)); b=raw[sl]; f=floats(b)
        if not np.isfinite(f).all(): raise ValueError('nonfinite embeddings')
        # RMS gate uses design columns only. Validation columns determine no search choices.
        rms[sl]=np.sqrt(np.mean(f[:,design].astype(float)**2,axis=1))
        tr,n=half_z(b[:,design],lut); te,_=half_z(b[:,~design],lut)
        ok=(n>=4)&(np.exp2(E)[None,:,None]<=rms[sl,None,None]/4)
        flat=tr.reshape(len(b),-1); mask=ok.reshape(len(b),-1)
        v=np.any(mask,axis=1); j=np.argmax(np.where(mask,np.abs(flat),-1.),axis=1)
        valid[sl]=v; pick[sl]=j; sg[sl]=np.where(flat[np.arange(len(b)),j]>=0,1.,-1.)
        testing[sl]=te.reshape(len(b),-1)
    # Swap entire held-out halves between similar rows. Preserves their own marginals, not coherence.
    quant=np.unique(np.quantile(rms,np.linspace(0,1,9)[1:-1])); strata=groups*8+np.searchsorted(quant,rms)
    peer=np.full(V,-1); order=np.argsort(strata,kind='stable')
    for block in np.split(order,np.flatnonzero(np.diff(strata[order]))+1):
        if len(block)>1:
            p=rng.permutation(block);peer[p]=np.roll(p,1)
    score=np.where(valid,sg*testing[np.arange(V),pick],np.nan)
    swap=np.where(valid&(peer>=0),sg*testing[np.maximum(peer,0),pick],np.nan)
    return dict(fold_score=score.astype('f4'),fold_swap=swap.astype('f4'),fold_bin=np.where(valid,E[pick//2],-99).astype('i2'))


def residual(x,group):
    answer=np.full(len(x),np.nan); ix=np.flatnonzero(np.isfinite(x)); ix=ix[np.argsort(group[ix],kind='stable')]
    for block in np.split(ix,np.flatnonzero(np.diff(group[ix]))+1):
        if len(block):answer[block]=x[block]-np.median(x[block])
    return answer.astype('f4')


def lognorm(x):
    return np.log(np.maximum(1e-30,np.sqrt(np.einsum('ij,ij->i',x,x,dtype=np.float64))))


def cosines(x,y):
    n=np.einsum('ij,ij->i',x,y,dtype=np.float64)
    return n/np.maximum(1e-30,np.exp(lognorm(x)+lognorm(y)))


@lru_cache(maxsize=1)
def shrink_masks():
    # One exponent of normalized BF16 suffices by dyadic scale equivariance. Ignore seam bins
    # in deficit scoring because a generic mantissa histogram need not be periodic at the seam.
    base=1+np.arange(128)/128.; masks=[]; rhos=[]; seen=set()
    for rho in np.linspace(.5,1.,4097):
        hole=~np.isin(np.arange(128),bits(rho*base)&127); hole[:4]=False; hole[-4:]=False
        if hole.sum()>=4 and hole.tobytes() not in seen:
            masks.append(hole);rhos.append(rho);seen.add(hole.tobytes())
    return np.array(masks),np.array(rhos)


def shrink_probe(hist):
    masks,rhos=shrink_masks()
    idx=np.random.default_rng(SEED+2).permutation(len(hist)); a,b=np.array_split(idx,2)
    def ratios(sub):
        counts=hist[sub].sum(axis=0,dtype='f8'); smooth=np.convolve(counts,np.ones(9)/9,mode='same')
        return (masks@counts)/np.maximum(1,masks@smooth)
    j=np.argmin(ratios(a)); r1=float(ratios(a)[j]);r2=float(ratios(b)[j])
    # Fixed, deliberately conservative gate, not a p-value. Always allow no identifiable shrink.
    gate=bool(r1<=.5 and r2<=.5)
    value=hist[:,masks[j]].sum(axis=1)/np.maximum(1,hist.sum(axis=1)) if gate else np.full(len(hist),np.nan)
    return value.astype('f4'),dict(rho_grid_representative=float(rhos[j]),design_deficit_ratio=r1,validation_deficit_ratio=r2,
                                    gate=gate,forbidden_bins=np.flatnonzero(masks[j]).tolist(),distinct_masks=len(masks))


def extract(args):
    p=Path(args.snapshot) if args.snapshot else mounted_snapshot(args.id)
    m=raw_tensors(p); inp=m['embed_tokens.weight'];head=m.get('lm_head.weight')
    if args.family in ('O21','A9','L70') and head is None: raise ValueError('untied family, head missing')
    V,d=inp.shape; lex=lexinfo(args.family,V); group=lex['strata']; peer=lex['neighbor']
    feat=get_folds(inp,group,args.chunk); inn=np.empty(V);out=np.full(V,np.nan); nc=np.full(V,np.nan)
    zero=np.empty(V);hist=np.zeros((V,128),dtype=np.uint16)
    if d>65535: raise ValueError('mantissa count overflow')
    for start in range(0,V,args.chunk):
        ids=np.arange(start,min(start+args.chunk,V)); u=inp[ids]; x=floats(u)
        v=(u&32767); zero[ids]=(v==0).mean(1); norm=(v>=128)&(v<32640)
        code=(u&127)+128*np.arange(len(ids))[:,None]
        hist[ids]=np.bincount(code[norm],minlength=len(ids)*128).reshape(len(ids),128)
        inn[ids]=lognorm(x)
        if head is not None:
            use=ids[ids<len(head)]; out[use]=lognorm(floats(head[use]))
            use=use[(peer[use]>=0)&(peer[use]<len(head))]
            if len(use):nc[use]=cosines(floats(head[use]),floats(head[peer[use]]))-cosines(floats(inp[use]),floats(inp[peer[use]]))
    feat['norm_abs']=np.abs(residual(inn,group)); feat['bit_zero']=zero.astype('f4')
    for k in (1,2,3):
        frac=hist[:,::2**k].sum(1)/np.maximum(hist.sum(1),1)
        feat[f'bit_low{k}_resid']=residual(frac,group)
    if head is not None:
        feat['ratio_group']=residual(out-inn,group);feat['nbr_contrast']=residual(nc,group)
    if args.head_placebo and head is not None:
        pfeat=get_folds(head,group[:len(head)],args.chunk)
        val=np.full(V,np.nan,'f4');val[:len(head)]=pfeat['fold_score']; feat['fold_head_placebo']=val
    feat['decay_violation'],decay=shrink_probe(hist)
    dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True);stem=f'rows_{args.family}_{args.id[:6]}'
    # Keep raw NaNs for evaluation; only the vocabulary adapter gives untestable rows a neutral rank.
    fold=feat['fold_score']; neutral=float(np.nanmedian(fold)) if np.isfinite(fold).any() else 0.
    np.savez_compressed(dest/f'{stem}.npz',**feat,score=np.where(np.isfinite(fold),fold,neutral))
    meta=dict(id=args.id,family=args.family,input_shape=list(inp.shape),head_shape=list(head.shape) if head is not None else None,
              folds_scorable=int(np.isfinite(feat['fold_score']).sum()),normal_counts=int(hist.sum()),ordinary_rows=int(lex['regular'].sum()),shrink=decay)
    (dest/f'{stem}.json').write_text(json.dumps(meta,indent=1)+'\n'); print(json.dumps(meta),flush=True)


def simulate(args):
    rng=np.random.default_rng(SEED+3); n=args.rows; d=args.width; summary={}; raw_cases={}
    for ratio in (.002,.01,.05,.1):
        allbits=[]; truth=[]
        for label in ('untouched','equal_signs','jitter_1pct','iid_gaussian'):
            scale=.02*np.exp(rng.uniform(-.3,.3,(n,1)))
            q=ratio*scale*rng.uniform(.8,1.2,(n,1)); a=floats(bits(rng.normal(size=(n,d))*scale))
            signs=np.where(rng.random((n,d))>.5,1.,-1.)
            change={'untouched':0.,'equal_signs':q*signs,'jitter_1pct':q*signs*(1+.01*rng.normal(size=(n,d))),
                    'iid_gaussian':q*rng.normal(size=(n,d))}[label]
            allbits.append(bits(a+change));truth.extend([label]*n)
        ix=rng.permutation(4*n); b=np.concatenate(allbits)[ix]; truth=np.array(truth)[ix]
        f=get_folds(b,np.zeros(4*n,int),args.chunk); res={}
        for method in ('fold_score','fold_swap'):
            sc=f[method]; res[method]={}
            for label in ('equal_signs','jitter_1pct','iid_gaussian'):
                ix=np.isin(truth,['untouched',label])&np.isfinite(sc)
                res[method][label]=dict(auc=float(roc_auc_score(truth[ix]==label,sc[ix])),n=int(ix.sum()),
                    above_3=int(((truth==label)&(sc>=3)).sum()),control_above_3=int(((truth=='untouched')&(sc>=3)).sum()))
        summary[str(ratio)]=res;raw_cases[f'{ratio}_labels']=truth;raw_cases[f'{ratio}_score']=f['fold_score'];raw_cases[f'{ratio}_swap']=f['fold_swap']
    path=Path(args.out);path.mkdir(parents=True,exist_ok=True)
    (path/'fold_synthetic.json').write_text(json.dumps(dict(seed=SEED+3,rows_per_arm=n,width=d,results=summary),indent=1)+'\n')
    np.savez_compressed(path/'fold_cases.npz',**raw_cases); print(json.dumps(summary,indent=1))


def main():
    parser=argparse.ArgumentParser(description=__doc__); a=parser.add_subparsers(dest='mode',required=True)
    x=a.add_parser('extract'); x.add_argument('--family',required=True,choices=['O21','L70','A9','G12','G31']);x.add_argument('--id',required=True)
    x.add_argument('--snapshot',help='exact mounted snapshot, no network fallback');x.add_argument('--head-placebo',action='store_true')
    s=a.add_parser('simulate');s.add_argument('--rows',type=int,default=512);s.add_argument('--width',type=int,default=2880)
    for p in (s,x):p.add_argument('--out',default=str(OUT));p.add_argument('--chunk',type=int,default=128)
    args=parser.parse_args();return extract(args) if args.mode=='extract' else simulate(args)

if __name__=='__main__':main()
