"""CPU-only probe of one *dense dequantized* gpt-oss-20b student snapshot. No hub access.

The native unpacker dequantizes [expert, output, input//32, 16] bytes, then
transposes axes 1/2. For the dense [expert,input,output] files that match this
convention, the scale applies along 32 consecutive *inputs* at fixed output.
The lower bound is conditional on this layout and the native MXFP4 starting set.
Never use the numeric values, layout or a grid fit from a second checkpoint.
"""
import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np

SEED = 92227
LEVELS = np.array([.5, 1., 1.5, 2., 3., 4., 6.], dtype=np.float64)
LAYERS = (2, 8, 14, 20)
PROJS = ('down_proj', 'gate_up_proj')
TILES = 4  # per layer, expert and projection; 32 input x 64 output


def scale_table():
    # Each positive bit pattern has <=4 matching exponents: for powers of two,
    # the nominal FP4 values .5,1,2,4; for 3*power-of-two, 1.5,3,6. Exclude E8M0 255=NaN.
    table = np.full((32768,4),255,dtype=np.int32)
    filled = np.zeros(32768,dtype=np.int32)
    for e in range(-127,128):
        real = np.ldexp(LEVELS, e)
        valid = real <= float.fromhex('0x1.fep+127')
        bits = real[valid].astype(np.float32).view(np.uint32)
        assert np.all((bits & 0xffff)==0)  # exact even for finite BF16 subnormals
        code = bits>>16
        table[code,filled[code]]=e+127; filled[code]+=1
    return table


def raw_counts(blocks,table):
    """Each row is one 32-element scale block, represented by raw BF16 bits."""
    a = blocks & 0x7fff
    if a.ndim!=2 or a.shape[1]!=32 or not np.all(a<0x7f80):
        raise ValueError('expected finite BF16 values in native 32-input blocks')
    rows=len(a); cand=table[a]; zero=(a==0).sum(axis=1)
    ind = cand + 256*np.arange(rows,dtype=np.int32)[:,None,None]
    votes=np.bincount(ind.ravel(),minlength=rows*256).reshape(rows,256)[:,:255]
    best=votes.max(axis=1)+zero
    return np.array([a.size,rows,int(zero.sum()),int(((cand[...,0]==255) & (a!=0)).sum()),
                     int((32-best).sum()),int((best==32).sum())],dtype=np.int64)


FIELDS=('coordinates','blocks','abs_zero','off_all_scales_scalar','off_best_shared_scale','exact_blocks')

def as_record(v):
    out=dict(zip(FIELDS,map(int,v)))
    out['hit_fraction']=1-out['off_best_shared_scale']/out['coordinates']
    return out


def paired_counts(tile,tab,rng):
    # Reassign output columns independently in each of 32 input rows, inside the
    # SAME 32x64 tile. Preserves all bits, per-input-row value/scale distributions,
    # expert, layer, projection, shape, type, and total number of 32-entry blocks.
    null=np.take_along_axis(tile,rng.random(tile.shape).argsort(axis=1),axis=1)
    return np.stack([raw_counts(tile.T,tab),raw_counts(null.T,tab)])


def open_dense(snapshot,filename,name,shape):
    path=snapshot/filename
    with path.open('rb') as fp:
        n=struct.unpack('<Q',fp.read(8))[0]
        if n<=0 or n>100_000_000: raise ValueError('invalid safetensors header length')
        header=json.loads(fp.read(n)); h=header[name]
    if h['dtype']!='BF16' or h['shape']!=list(shape):
        raise ValueError(f'{name}: expected native-transposed dense BF16 {shape}, got {h}')
    lo,hi=h['data_offsets']; off=8+n
    if lo<0 or hi-lo!=2*math.prod(shape) or off+hi>path.stat().st_size: raise ValueError('invalid tensor extent')
    return np.memmap(path,mode='r',offset=off+lo,shape=shape,dtype='<u2')


def snapshot_run(path):
    wm=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
    if any('mlp.experts.' in n and n.endswith(('_blocks','_scales')) for n in wm):
        raise ValueError('packed expert representation; cannot diagnose post-dequantization drift in those bytes')
    tab=scale_table(); sel=np.random.default_rng(SEED); null=np.random.default_rng(SEED+1)
    counts=np.zeros((2,len(FIELDS)),dtype=np.int64); detail={}
    for l in LAYERS:
        for p in PROJS:
            name=f'model.layers.{l}.mlp.experts.{p}'; h=2880; o=2880 if p=='down_proj' else 5760
            a=open_dense(path,wm[name],name,(32,h,o)); by_expert=[]; per=np.zeros_like(counts)
            for expert in range(32):
                v=np.zeros_like(counts); width=o//64
                for tile_id in sel.choice((h//32)*width,size=TILES,replace=False):
                    i,j=divmod(int(tile_id),width); t=a[expert,i*32:(i+1)*32,j*64:(j+1)*64]
                    v+=paired_counts(t,tab,null)
                per+=v; by_expert.append([as_record(r) for r in v])
            detail[name]=dict(dtype='BF16',shape=list(a.shape),counts=[as_record(r) for r in per],paired_by_expert=by_expert)
            counts+=per; del a
    return dict(mode='one_real_snapshot',seed=SEED,layers=LAYERS,projections=PROJS,tiles_per_expert=TILES,
                order=['native_axis','within_tile_null'],total=[as_record(r) for r in counts],detail=detail)


def calibration():
    # Known dyadic samples. Nonzero perturbations either leave the union or change sign only.
    # This validates the mechanical bound, not a training/dose model.
    tab=scale_table(); rng=np.random.default_rng(SEED); null=np.random.default_rng(SEED+1)
    e=rng.integers(-11,-2,size=64); x=np.ldexp(rng.choice(LEVELS,size=(32,64)),e)
    x[::8,:]=0.; raw=(x.astype(np.float32).view(np.uint32)>>16).astype(np.uint16)
    idx=rng.choice(np.flatnonzero(raw),256,replace=False)
    off=raw.copy(); off.flat[idx]+=1  # one BF16 ulp away from a valid normal significand (0 or 64)
    flip=raw.copy(); flip.flat[idx]^=0x8000
    result={}
    for name,t in [('native',raw),('one_ulp_off_grid',off),('sign_only_on_grid',flip)]:
        v=paired_counts(t,tab,null); result[name]=dict(n_changed=int(np.count_nonzero(raw!=t)),native=as_record(v[0]),matched_shuffle=as_record(v[1]))
    return dict(mode='synthetic_cpu_not_student_data',seed=SEED,cases=result)


def main():
    ap=argparse.ArgumentParser(description=__doc__); g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--snapshot',type=Path); g.add_argument('--calibration',action='store_true'); ap.add_argument('--output',type=Path)
    a=ap.parse_args(); out=calibration() if a.calibration else snapshot_run(a.snapshot)
    s=json.dumps(out,indent=1,allow_nan=False)+'\n'
    if a.output: a.output.write_text(s)
    else: print(s,end='')

if __name__=='__main__': main()
