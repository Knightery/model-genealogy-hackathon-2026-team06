#!/usr/bin/env python3
"""Full upper-half expert residual/gradient projections on one public O21 endpoint.

  cd ~/wg && CUDA_VISIBLE_DEVICES=$GPU /home/team06/model-genealogy/.venv/bin/python -u agents/ThinkWeight/wpower.py $id

13 sources x 4 capabilities at two origins. No optimization: one joint four-prompt
mean-target-token CE backward per cell. The same immutable W-decode(W) is paired
with ALL gradient coordinates at both origins, even on zero-residual/zero-grad words.
Only 32-expert sufficient statistics are emitted, never a multi-billion-word vector.
"""
import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import wdir_train as wd
from wprof_train import atomic
import numpy as np
import torch
import triton
import triton.language as tl

rw = wd.rw
LAYERS = tuple(range(12,24))
PROJS = ('down_proj','gate_up_proj')
DIRS = ('sign','adam','raw')
ORIGINS = ('student','restored')
NE, B = 32, 4096
GROUP = (len(LAYERS),NE,len(PROJS))
CELL = (len(ORIGINS),len(wd.CAPS),len(wd.SOURCES))
VERSION = 'wpower-full-v1'


@triton.jit
def _index(e, x, O:tl.constexpr, S0:tl.constexpr, S1:tl.constexpr, S2:tl.constexpr):
    return e*S0+(x//O)*S1+(x%O)*S2


@triton.jit
def _pack(W,Q,ST,N:tl.constexpr,O:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,T:tl.constexpr):
    # Q is a contiguous decoded COPY. Overwrite it with the residual, never touch W.
    k=tl.program_id(0); e=tl.program_id(1); x=k*T+tl.arange(0,T); valid=x<N
    w=tl.load(W+_index(e,x,O,S0,S1,S2),mask=valid,other=0.).to(tl.float32)
    addr=Q+e*N+x; q=tl.load(addr,mask=valid,other=0.).to(tl.float32)
    d=w-q; r=d.to(tl.bfloat16); rf=r.to(tl.float32)
    # Numerical exactness (signed zero is numerically zero). Fail closed on ANY
    # narrowed residual mismatch or failed reconstruction, not just a tolerance test.
    bad=(rf!=d)|((rf+q)!=w)
    tl.store(addr,r,mask=valid)
    out=ST+3*(e*tl.num_programs(0)+k)
    tl.store(out,tl.sum(d*d,axis=0)); tl.store(out+1,tl.sum((d!=0.).to(tl.int32),axis=0))
    tl.store(out+2,tl.sum((bad&valid).to(tl.int32),axis=0))


@triton.jit
def _project(G,R,ST,N:tl.constexpr,O:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,T:tl.constexpr):
    k=tl.program_id(0); e=tl.program_id(1); x=k*T+tl.arange(0,T); valid=x<N
    g=tl.load(G+_index(e,x,O,S0,S1,S2),mask=valid,other=0.).to(tl.float32)
    r=tl.load(R+e*N+x,mask=valid,other=0.).to(tl.float32)
    sig=tl.where(g>0.,-1.,tl.where(g<0.,1.,0.)); raw=-g
    adam=tl.div_rn(raw,tl.abs(g)+1.e-8)
    out=ST+6*(e*tl.num_programs(0)+k)
    tl.store(out,tl.sum(r*sig,axis=0)); tl.store(out+1,tl.sum(r*adam,axis=0)); tl.store(out+2,tl.sum(r*raw,axis=0))
    tl.store(out+3,tl.sum((g!=0.).to(tl.int32),axis=0)); tl.store(out+4,tl.sum(adam*adam,axis=0)); tl.store(out+5,tl.sum(raw*raw,axis=0))


@torch.no_grad()
def residuals(model, data):
    tables=rw.tables(); params=[]; residual=[]; audit={}; tile_refs={}
    for l,layer in enumerate(LAYERS):
        for j,proj in enumerate(PROJS):
            name=f'model.layers.{layer}.mlp.experts.{proj}'
            p=model.get_parameter(name); ne,ni,no=p.shape; n=ni*no
            if tuple(p.shape)!=(NE,2880,2880*(j+1)) or p.dtype!=torch.bfloat16 or not p.is_cuda:
                raise ValueError(('native layout mismatch',name))
            q=p.detach().clone(memory_format=torch.contiguous_format)
            stats=rw.restore_tensor(q,tables); stats.pop('tile_accepted')
            refs=[]
            for e,ig,og in rw.CHECK_TILES:
                ix=(e,slice(ig*32,(ig+1)*32),slice(og*64,(og+1)*64))
                raw=wd.words(p[ix]); expected=wd.nb.decode(raw.T)[0].T
                np.testing.assert_array_equal(wd.words(q[ix]),expected)
                refs.append((ix,expected,wd.f32(raw)-wd.f32(expected)))
            nk=triton.cdiv(n,B); tmp=torch.empty((NE,nk,3),device=p.device,dtype=torch.float32)
            _pack[(nk,NE)](p,q,tmp,n,no,*p.stride(),B,num_warps=4,enable_fp_fusion=False)
            z=tmp.sum(1,dtype=torch.float64).cpu().numpy()
            if np.any(z[:,2]) or not np.isfinite(z).all():
                raise ValueError(('BF16 residual packing/reconstruction not exact',name,z[:,2].sum()))
            np.testing.assert_allclose(z[:,0].sum(),stats['edit_l2_squared'],atol=1e-18,rtol=1e-6)
            for ix,expected,r in refs:
                np.testing.assert_array_equal(q[ix].float().cpu().numpy(),r)
            tile_refs[name]=[(ix,w) for ix,w,_ in refs]
            data['residual_sq'][l,:,j]=z[:,0]; data['r_nonzero'][l,:,j]=z[:,1].astype(np.int64)
            data['coord_count'][l,:,j]=n
            audit[name]=stats; params.append(p); residual.append(q)
    if data['coord_count'].sum()!=9555148800 or not data['residual_sq'].sum()>0:
        raise ValueError('wrong coordinate count or empty residual')
    return params,residual,audit,tile_refs


def batches(tok):
    chosen=wd.examples(tok)
    # Same two prompts from each of the two wprof folds, gathered into ONE batch.
    groups=[[chosen[c][i] for i in (0,2,1,3)] for c in wd.CAPS]
    out={}; digest=np.empty((len(groups),len(wd.SOURCES)),dtype='U64')
    for c,group in enumerate(groups):
        for s in range(len(wd.SOURCES)):
            rows=[pre+ans[s] for _,pre,ans in group]; lengths=[len(row)-1 for row in rows]
            t=max(lengths); x=torch.full((len(rows),t),tok.pad_token_id,dtype=torch.long); mask=torch.zeros_like(x)
            batch=[]; cols=[]; tgt=[]; h=hashlib.sha256()
            for i,((_,pre,ans),row,m) in enumerate(zip(group,rows,lengths,strict=True)):
                x[i,:m]=torch.tensor(row[:-1]); mask[i,:m]=1; n=len(ans[s]); batch+=[i]*n
                cols.extend(range(len(pre)-1,m)); tgt.extend(ans[s]); h.update(np.array([m,n,*row],dtype='<i4').tobytes())
            digest[c,s]=h.hexdigest()
            out[c,s]=(x.cuda(),mask.cuda(),torch.tensor(batch,device='cuda'),torch.tensor(cols,device='cuda'),torch.tensor(tgt,device='cuda'))
    fields={k:np.array([[fn(p) for p in g] for g in groups]) for k,fn in
            [('prompt_ids',lambda p:p[0]),('target_lengths',lambda p:len(p[2][0])),('prefix_lengths',lambda p:len(p[1]))]}
    fields['target_tokens']=np.array([[out[c,s][-1].numel() for s in range(len(wd.SOURCES))] for c in range(len(groups))],dtype=np.int32)
    if np.any(fields['target_tokens']!=fields['target_lengths'].sum(-1)[:,None]):
        raise ValueError('source token imbalance')
    fields['input_sha256']=digest
    return out,fields


def extract(tag,dest):
    t0=time.monotonic()
    if torch.cuda.device_count()!=1:
        raise ValueError('expose one assigned H100')
    path,=Path(rw.fwd.HUB).glob(f'models--henryac--{tag}*/snapshots/*')
    cfg=json.loads((path/'config.json').read_text())
    if cfg.get('model_type')!='gpt_oss' or cfg.get('quantization_config') or cfg['num_hidden_layers']!=24:
        raise ValueError('dense native O21 required')
    tok=wd.AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    inputs,fields=batches(tok)
    data=dict(student=np.array(tag),origins=np.array(ORIGINS),directions=np.array(DIRS),layers=np.array(LAYERS),proj_names=np.array(PROJS),
              caps=np.array(wd.CAPS),sources=np.array(wd.SOURCES),residual_sq=np.empty(GROUP),r_nonzero=np.empty(GROUP,np.int64),
              coord_count=np.empty(GROUP,np.int64),dot=np.empty((*CELL,3,*GROUP)),dir_sq=np.empty((*CELL,3,*GROUP)),
              grad_nonzero=np.empty((*CELL,*GROUP),np.int64),loss=np.empty(CELL),flags=np.full(CELL,-1,np.int8),**fields)
    model,info=wd.AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16,device_map={'':'cuda:0'},
        attn_implementation='eager',experts_implementation='grouped_mm',use_kernels=False,
        local_files_only=True,trust_remote_code=False,output_loading_info=True)
    for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
        if info.get(k): raise ValueError((k,info[k]))
    model.eval().requires_grad_(False)
    params,rvec,audit,refs=residuals(model,data)
    print(f'WPOWER_RESIDUAL {tag} words={data["coord_count"].sum()} R²={data["residual_sq"].sum():.8g} setup_s={time.monotonic()-t0:.1f}',flush=True)
    # Only the upper decoder wrappers checkpoint. Their submodules, including
    # attention, stay in eval mode, both here and at the restored origin.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    for i in LAYERS:
        layer=model.model.layers[i]
        if not layer.gradient_checkpointing: raise RuntimeError('decoder checkpointing unavailable')
        layer.training=True
    # Reuse tile workspace across leaves on the autograd device stream; each sum
    # is enqueued before the next reduction. No param-size FP32 scratch or gradient archive.
    max_nk=max(triton.cdiv(p.shape[1]*p.shape[2],B) for p in params)
    scratch=torch.empty((NE*max_nk*6,),device='cuda',dtype=torch.float32)
    summed=torch.empty((len(LAYERS),NE,2,6),device='cuda',dtype=torch.float64)
    seen=set()
    # Exact old layer-20 mask, evaluated during the same leaf hook: identical loss,
    # origin, gradients and reduction rule as the full layer-20 down statistic.
    mk=LAYERS.index(20)*len(PROJS)+PROJS.index('down_proj')
    coord,_,_=wd.coordinates()
    mi=tuple(torch.as_tensor(i,device='cuda') for i in np.unravel_index(coord,rvec[mk].shape))
    mr=rvec[mk][mi].view(NE,1,-1); mn=mr.shape[-1]; mt=triton.cdiv(mn,B)
    ms=torch.empty(6,device='cuda',dtype=torch.float64)
    data.update(mask_dot=np.empty((*CELL,3)),mask_dir_sq=np.empty((*CELL,3)),
                mask_residual_sq=np.array(mr.double().square().sum().item()),mask_count=np.array(len(coord)))
    def hook(k):
        def reduce(p):
            if k in seen or p.grad is None or p.grad.dtype!=torch.bfloat16:
                raise RuntimeError('unexpected full leaf gradient')
            g=p.grad; ne,ni,no=g.shape; n=ni*no; nk=triton.cdiv(n,B)
            tmp=scratch[:ne*nk*6].view(ne,nk,6)
            _project[(nk,ne)](g,rvec[k],tmp,n,no,*g.stride(),B,num_warps=4,enable_fp_fusion=False)
            summed[k//2,:,k%2].copy_(tmp.sum(1,dtype=torch.float64))
            if k==mk:
                mg=g[mi].view_as(mr); tmp=scratch[:NE*mt*6].view(NE,mt,6)
                _project[(mt,NE)](mg,mr,tmp,mn,mn,*mg.stride(),B,num_warps=4,enable_fp_fusion=False)
                ms.copy_(tmp.sum((0,1),dtype=torch.float64))
            p.grad=None
            seen.add(k)
        return reduce
    hooks=[p.requires_grad_(True).register_post_accumulate_grad_hook(hook(k)) for k,p in enumerate(params)]
    for a,label in enumerate(ORIGINS):
        if label=='restored':
            # No disk reload, other model, stage information or parent weights. rw.restore
            # certifies raw disk orientation and CPU decisions at 144 native tiles.
            with torch.no_grad():
                restored=rw.restore(model,path)
                for name,z in audit.items():
                    if z!=restored['tensors'][name]:
                        raise ValueError(('live full decoder differs from initial copy',name))
                    p=model.get_parameter(name)
                    for ix,w in refs[name]: np.testing.assert_array_equal(wd.words(p[ix]),w)
        for c,cap in enumerate(wd.CAPS):
            for s in range(len(wd.SOURCES)):
                x,m,rows,cols,tgt=inputs[c,s]
                h=model.model(input_ids=x,attention_mask=m,use_cache=False).last_hidden_state
                logits=model.lm_head(h[rows,cols]); loss=torch.nn.functional.cross_entropy(logits.float(),tgt,reduction='mean')
                seen.clear(); loss.backward()
                if len(seen)!=len(params) or any(p.grad is not None for p in params):
                    raise RuntimeError('missing/retained dense gradients')
                z=summed.cpu().numpy(); cell=(a,c,s)
                if not np.isfinite(z).all() or not torch.isfinite(loss): raise ValueError(('nonfinite projection',cell))
                data['dot'][cell]=np.moveaxis(z[...,:3],-1,0)
                data['dir_sq'][cell]=np.moveaxis(z[...,3:],-1,0)
                data['grad_nonzero'][cell]=z[...,3].astype(np.int64)
                md=ms.cpu().numpy(); data['mask_dot'][cell]=md[:3]; data['mask_dir_sq'][cell]=md[3:]
                data['loss'][cell]=loss.item(); data['flags'][cell]=0
                del h,logits,loss
            print(f'WPOWER_GROUP {tag} origin={label} cap={cap} cells={len(wd.SOURCES)} elapsed_s={time.monotonic()-t0:.1f}',flush=True)
    for h in hooks: h.remove()
    if np.any(data['flags']) or np.any(data['grad_nonzero']>data['coord_count']): raise RuntimeError('incomplete output')
    data['meta_json']=np.array(json.dumps(dict(status='complete',schema=VERSION,endpoint=tag,coordinate_count=int(data['coord_count'].sum()),
        axes='dot/dir_sq[origin,cap,source,direction,layer,expert,projection]; residual_sq/r_nonzero/coord_count[layer,expert,projection]',
        residual='W_student - decode(W_student); every one of the 9555148800 upper-half words certified BF16-lossless against FP32 subtraction and exact FP32 reconstruction; fixed at both origins',
        origins='first actual native student, then same model with all 48 dense expert tensors natively restored; no other parameters changed',
        directions='sign=-sgn(g), adam=-g/(abs(g)+1e-8), raw=-g; mean target-token NLL gradients at the indicated origin. No LR multiplication, training run or optimizer step.',
        aggregation='all words, no sample/filter; per-4096-word FP32 reductions then FP64 sum per native expert/layer/projection. dir_sq is direction squared norm (not gradient normalized).',
        mask='mask_* repeat the same loss, live gradient and descent rule on the predeclared layer-20 down wd.coordinates() only; no inverse-probability weighting',
        batch='single right-padded 4-prompt batch per capability/source in stored order: first 2 prompts from each wprof fold. Identical input IDs/masks reused at both origins. Prefix and padding excluded from CE.',
        hooks='24 immediate post-accumulate gradient reductions, both upper expert projections at each of layers 12..23, no other trainable params',
        restore=restored,torch=str(torch.__version__),transformers=rw.hf_version,triton=triton.__version__,device=torch.cuda.get_device_name(),
        peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,seconds_before_save=time.monotonic()-t0),allow_nan=False))
    atomic(dest,data)
    print('WPOWER_DONE',tag,dest,dest.stat().st_size,f'{time.monotonic()-t0:.1f}s',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('student',choices=('5ea7dc','397bf0'))
    a=ap.parse_args(); rw.OUT.mkdir(parents=True,exist_ok=True); dest=rw.OUT/f'power_{a.student}.npz'
    with dest.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if dest.exists():
            with np.load(dest,allow_pickle=False) as z:
                meta=json.loads(z['meta_json'].item())
                if meta.get('schema')!=VERSION or meta.get('endpoint')!=a.student or meta.get('status')!='complete' or np.any(z['flags']):
                    raise ValueError(f'invalid existing output; not overwriting {dest}')
            print('WPOWER_SKIP_COMPLETE',dest,flush=True)
        else:
            extract(a.student,dest)


if __name__=='__main__':
    main()
