#!/usr/bin/env python3
"""Native O21 block restore + paired FwdGain scoring. No base, labels, generation or disk weight edits.
Only the selected student's native BF16 weights/tokenizer, the existing FwdGain teacher corpus and
the SAME student's saved endpoint logprobs (QC only) are opened. Both experts in all 24 layers.
On reserved node GPU: see --help. All c/flat/rc are batched together exactly like fwd.py; only
flat/rc are saved. Missing teacher content/reasoning is never manufactured. One A100/H100 80 GB.
"""
import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

for key in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY'):
    os.environ[key]='1'

import numpy as np
import torch
import triton
import triton.language as tl
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as hf_version

import native_block as nb
import expert_replay as er

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'agents/FwdGain'))
import fwd

ORDER=('5ea7dc','397bf0','9e85d3','d13727','466465')
OUT=ROOT/'results/ThinkWeight'
FIELDS=('words','unambiguous','accepted','changed_words','accepted_zeros','blocks','blocks_with_winner','nonfinite')
CHECK_TILES=((0,0,1),(17,38,11),(31,89,30))


def tables():
    # Precompute the exact CPU decision for one (magnitude, scale), including BF16
    # under/overflow, the tie flag, and the quarter-gap flag. Zero canonicalized later.
    mag=np.arange(0x7f80,dtype=np.uint16); x=er.f32(mag).astype(float)
    lut=np.zeros((255,32768),np.int32)
    with np.errstate(over='ignore',invalid='ignore'):
        for e in range(-127,128):
            rel=np.ldexp(x,-e); k=np.searchsorted(nb.MID,rel); center=nb.LEVEL[k]
            q=er.bf(np.ldexp(center,e)).astype(np.int32)
            unique=(q<0x7f80)&~((k<len(nb.MID))&(rel==nb.MID[k.clip(0,len(nb.MID)-1)]))
            near=abs(rel-center)<=.25*nb.GAP[k]
            lut[e+127,:len(x)]=q | (unique.astype(np.int32)<<16) | (near.astype(np.int32)<<17)
    return [torch.from_numpy(a).cuda() for a in (er.LO,er.HI,lut)]


@triton.jit
def _total(x):
    return tl.sum(tl.sum(x.to(tl.int32),axis=0),axis=0)


@triton.jit
def _restore(W,LO,HI,TAB,STAT,ENERGY,O:tl.constexpr,I:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr):
    # One program owns 64 independent 32-input blocks at consecutive outputs.
    pid=tl.program_id(0); c=tl.arange(0,64); i=tl.arange(0,32); group=pid//(O//64)
    e=group//(I//32); row=(group%(I//32))*32+i; col=(pid%(O//64))*64+c
    ptr=W+e*S0+row[:,None]*S1+col[None,:]*S2
    w=tl.load(ptr).to(tl.uint16).to(tl.int32); mag=w&32767
    lo=tl.load(LO+mag).to(tl.int32); hi=tl.load(HI+mag).to(tl.int32)
    on=(mag!=0)&(lo<=hi); anchor=tl.max(tl.where(on,mag,0),axis=0)
    la=tl.load(LO+anchor).to(tl.int32); ha=tl.load(HI+anchor).to(tl.int32)
    peak=tl.full((64,),-1,tl.int32)
    for j in tl.static_range(4):
        s=la+j; vote=tl.sum((on&(lo<=s[None,:])&(hi>=s[None,:])).to(tl.int32),axis=0)
        peak=tl.maximum(peak,tl.where((anchor!=0)&(s<=ha),vote,-1))
    seen=tl.full((64,),False,tl.int1); first=tl.full((32,64),0,tl.int32)
    unique=tl.full((32,64),True,tl.int1); close=tl.full((32,64),True,tl.int1)
    for j in tl.static_range(4):
        s=la+j; vote=tl.sum((on&(lo<=s[None,:])&(hi>=s[None,:])).to(tl.int32),axis=0)
        win=(anchor!=0)&(s<=ha)&(vote==peak)&(peak>=4)
        code=tl.load(TAB+(s[None,:]+127)*32768+mag,mask=win[None,:],other=0)
        q=code&32767; q=tl.where(q==0,0,q|(w&32768))
        unique=unique&(~win[None,:]|(((code&65536)!=0)&(~seen[None,:]|(first==q))))
        close=close&(~win[None,:]|((code&131072)!=0))
        first=tl.where((win&~seen)[None,:],q,first); seen=seen|win
    unique=unique&seen[None,:]; trust=unique&close; out=tl.where(trust,first,w)
    tl.store(ptr,out.to(tl.int16)); st=STAT+pid*8
    tl.store(st,2048); tl.store(st+1,_total(unique)); tl.store(st+2,_total(trust)); tl.store(st+3,_total(out!=w))
    tl.store(st+4,_total(trust&(first==0))); tl.store(st+5,64); tl.store(st+6,tl.sum(seen.to(tl.int32),0)); tl.store(st+7,_total(mag>=32640))
    dx=(w.to(tl.uint32)<<16).to(tl.float32,bitcast=True)-(out.to(tl.uint32)<<16).to(tl.float32,bitcast=True)
    tl.store(ENERGY+pid,tl.sum(tl.sum(dx*dx,axis=0),axis=0))


def restore_tensor(p,tables):
    e,i,o=p.shape
    if p.dtype!=torch.bfloat16 or i%32 or o%64: raise ValueError('unexpected expert tensor layout')
    n=e*(i//32)*(o//64); stat=torch.empty((n,8),device='cuda',dtype=torch.int32); energy=torch.empty(n,device='cuda')
    _restore[(n,)](p.view(torch.int16),*tables,stat,energy,o,i,*p.stride(),num_warps=4)
    z=dict(zip(FIELDS,stat.sum(0,dtype=torch.int64).tolist())); z['edit_l2_squared']=float(energy.sum(dtype=torch.float64))
    z['tile_accepted']=[int(stat[(ee*(i//32)+r)*(o//64)+c,2]) for ee,r,c in CHECK_TILES]
    if z['nonfinite'] or z['words']!=p.numel() or not np.isfinite(z['edit_l2_squared']): raise ValueError(('invalid restore',z))
    return z


def restore(model,path):
    wm=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']; tab=tables(); result={}
    for layer in range(24):
        for k,suffix in enumerate(er.NAMES[:2]):
            name=f'model.layers.{layer}.{suffix}'; p=model.get_parameter(name)
            if tuple(p.shape)!=er.SHAPES[k] or p.dtype!=torch.bfloat16: raise ValueError(('unexpected dense layout',name,p.shape))
            # Three separated real native 32-input x 64-output tiles. CPU sees actual disk
            # words; reject wrong orientation before edits, wrong CUDA decoding after edits.
            samples=[]
            with safe_open(path/wm[name],framework='pt',device='cpu') as sf:
                sl=sf.get_slice(name)
                if sl.get_dtype()!='BF16' or list(sl.get_shape())!=list(p.shape): raise ValueError('disk layout mismatch')
                for e,r,c in CHECK_TILES:
                    idx=(e,slice(32*r,32*r+32),slice(64*c,64*c+64)); cpu=sl[idx].contiguous().view(torch.int16).numpy().view(np.uint16)
                    if not np.array_equal(p[idx].contiguous().view(torch.int16).cpu().numpy().view(np.uint16),cpu): raise ValueError('runtime/disk mismatch: '+name)
                    expected,accepted=nb.decode(cpu.T)[:2]
                    samples.append((idx,expected.T,int(accepted.sum())))
            z=restore_tensor(p,tab)
            for (idx,expected,accepted),actual_count in zip(samples,z.pop('tile_accepted'),strict=True):
                if actual_count!=accepted: raise ValueError('CPU/GPU coverage mismatch: '+name)
                np.testing.assert_array_equal(p[idx].contiguous().view(torch.int16).cpu().numpy().view(np.uint16),expected,err_msg=name)
            result[name]=z
        print('restored layer',layer,flush=True)
    total={k:sum(v[k] for v in result.values()) for k in next(iter(result.values()))}
    return dict(tensors=result,total=total,cpu_checked_tiles=3*48,accepted_fraction=total['accepted']/total['words'],
                changed_fraction=total['changed_words']/total['words'],unchanged_parameters=sorted(set(dict(model.named_parameters()))-set(result)))


def pack(tok):
    with open(Path(fwd.ROOT)/'data/corpus_raw.jsonl') as f: rows=[r for line in f if (r:=json.loads(line))['kind']=='teacher']
    if len(rows)!=1920 or len({r['text_id'] for r in rows})!=1920: raise ValueError('expected all 1920 distinct cached teacher texts')
    fam=fwd.family(tok); its=[]
    if fam!='harmony': raise ValueError('expected own Harmony template')
    for ri,r in enumerate(rows):
        for v,parts in fwd.pieces(tok,fam,r).items():
            e=fwd.encode(tok,parts)
            if e['n_a']+e['n_b']>0: its.append(dict(row=ri,text_id=r['text_id'],variant=v,**e))
    return rows,its


def baseline_qc(model,its,pad,budget,tag):
    # Reproduce three complete batches at original positions, not three singletons.
    batches=[]; cur=[]
    for it in sorted(its,key=lambda z:-len(z['ids'])):
        if cur and (len(cur)+1)*len(cur[0]['ids'])>budget: batches.append(cur); cur=[]
        cur.append(it)
    if cur:batches.append(cur)
    if (budget,len(its),len(batches),len(batches[0]),len(batches[0][0]['ids']),pad)!=(24000,4994,89,27,861,199999):
        raise ValueError('does not reproduce the archived O21 endpoint batch plan')
    groups=[batches[j] for j in sorted({0,len(batches)//2,3*len(batches)//4})]
    key=lambda x:(x['text_id'],x['variant']); whole={key(i):i for i in its}; chosen={key(i):i for b in groups for i in b}; records={}; seen=set()
    with gzip.open(ROOT/'results/FwdGain'/f'lp_{tag}.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line); k=key(r); i=whole[k]
            if k in seen or (i['n_pre'],i['n_a'],i['n_b'])!=(r['n_prefix'],r['n_a'],r['n_b']):raise ValueError('endpoint span mismatch: '+str(k))
            if k[1]=='rc' and (i['n_open'],i['n_close'])!=(r['n_open'],r['n_close']):raise ValueError('endpoint channel mismatch')
            seen.add(k)
            if k in chosen: records[k]=r['tok_lp']
    if seen!=whole.keys():raise ValueError('endpoint row/variant mismatch')
    out=[]
    for b in groups:
        fwd.score(model,b,'cuda:0',pad,budget,tag+' endpoint QC')
        diff=np.concatenate([np.asarray(i.pop('lp'))-records[key(i)] for i in b])
        out.append(dict(batch_size=len(b),max_length=len(b[0]['ids']),tokens=len(diff),mean_diff=float(diff.mean()),mean_abs=float(abs(diff).mean()),max_abs=float(abs(diff).max())))
    return out


def record(i):
    lp=i['lp']; na=i['n_a']; r=dict(text_id=i['text_id'],variant=i['variant'],n_prefix=i['n_pre'],n_a=na,lp_a=round(sum(lp[:na]),4),
        n_b=i['n_b'],lp_b=round(sum(lp[na:]),4),tok_lp=[round(x,4) for x in lp])
    if i['variant']=='rc':r.update(n_open=i['n_open'],n_close=i['n_close'])
    return r


def save_meta(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n');tmp.replace(path)


@torch.no_grad()
def main(tag,budget):
    start=time.monotonic(); OUT.mkdir(parents=True,exist_ok=True); dest=OUT/f'lp_rollback_{tag}.jsonl.gz'; meta=OUT/f'lp_rollback_{tag}.meta.json'
    if dest.exists():raise FileExistsError(dest)
    path,=list(Path(fwd.HUB).glob(f'models--henryac--{tag}*/snapshots/*')); cfg=json.loads((path/'config.json').read_text())
    if cfg.get('model_type')!='gpt_oss' or cfg.get('quantization_config') or torch.cuda.device_count()!=1:raise ValueError('one visible GPU, native dense GPT-OSS only')
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False); rows,its=pack(tok); pad=tok.pad_token_id or 0
    model,info=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map={'':'cuda:0'},use_kernels=False,
                     local_files_only=True,trust_remote_code=False,output_loading_info=True)
    for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
        if info.get(k):raise ValueError((k,info[k]))
    model.eval().requires_grad_(False);qc=baseline_qc(model,its,pad,budget,tag)
    obj=dict(status='pending',model=tag,family='harmony',budget=budget,input_teacher_texts=len(rows),endpoint_batch_qc=qc,
             torch=str(torch.__version__),transformers=hf_version,triton=triton.__version__,device=torch.cuda.get_device_name())
    save_meta(meta,obj)
    if any(not (b['mean_abs']<=.001 and b['max_abs']<=.05) for b in qc):raise ValueError('pre-restore endpoint calibration failed; see '+str(meta))
    t=time.monotonic();obj['restore']=restore(model,path);obj['restore_seconds']=time.monotonic()-t;save_meta(meta,obj)
    t=time.monotonic();fwd.score(model,its,'cuda:0',pad,budget,tag+' rollback');obj['score_seconds']=time.monotonic()-t
    tmp=dest.with_suffix('.tmp'); agg={}; counts={}; totals={}; included=set()
    with gzip.open(tmp,'wt',compresslevel=4) as f:
        for i in sorted(its,key=lambda z:(z['row'],z['variant'])):
            v=i['variant']; lp=i['lp']; counts[v]=counts.get(v,0)+1;totals[v]=totals.get(v,0)+len(lp)
            if len(lp)!=i['n_a']+i['n_b'] or not np.isfinite(lp).all(): raise ValueError('incomplete/nonfinite logprob row')
            if v not in ('flat','rc'):continue
            s=agg.setdefault(v,{}).setdefault(rows[i['row']]['source'],[0.,0]); s[0]+=sum(lp); s[1]+=len(lp); included.add(i['row'])
            f.write(json.dumps(record(i),allow_nan=False)+'\n')
    obj.update(status='complete',seconds=time.monotonic()-start,by_variant_scored=counts,rows=sum(counts[v] for v in ('flat','rc')),
           by_variant={v:counts[v] for v in ('flat','rc')},target_tokens=sum(totals[v] for v in ('flat','rc')),texts_without_emittable_variant=len(rows)-len(included),
           nan_tokens=0,mean_lp={v:{s:round(a/n,4) for s,(a,n) in d.items()} for v,d in agg.items()},peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    tmp.replace(dest);save_meta(meta,obj);print('ROLLBACK_DONE',tag,dest,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('student',choices=ORDER)
    ap.add_argument('--budget',type=int,choices=[24000],default=24000,help='original FwdGain O21 padded-token budget');a=ap.parse_args();main(a.student,a.budget)
