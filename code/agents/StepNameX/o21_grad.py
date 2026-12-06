"""StepName on native BF16 GPT-OSS. Score each edge only at its actual parent."""
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from collections import Counter

import torch
from torch.nn import functional as F
from safetensors import safe_open
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'results/StepNameX'
sys.path.insert(0, str(HERE.parent / 'FuncGrad'))
from fg import load_texts

CAPS = ('reasoning', 'IF', 'math', 'agentic')
TEACHERS = ('beam','ergo','inkling','large','large3','maverick','muse','nemotron')
MAXLEN = 1024
# Full expert down_proj at depth 16 and eight evenly spaced Q/K pairs.
NAMES = [f'model.layers.{i}.self_attn.{q}_proj.weight' for i in range(2,24,3) for q in ('q','k')]+['model.layers.16.mlp.experts.down_proj']
DVC = torch.device('cuda:0')
BUDGET = int(os.environ.get('O21_BATCH_TOKENS','1024'))
STAGES = json.loads((HERE / 'o21_edges.json').read_text())

def dump(path, data):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(data, indent=1, allow_nan=False)); tmp.replace(path)

def unique(paths):
    (p,) = list(paths); return p

def locate(m):
    if m == 'gpt-oss-20b':
        return unique((ROOT/'hf/pub').glob('models--unsloth--gpt-oss-20b-BF16/snapshots/*'))
    return unique(Path('/var/cache/genealogy-hackathon/hub').glob(f'models--henryac--{m}*/snapshots/*'))

def render(tok, rows, cap):
    rep_path = HERE / 'repairs.json'; repairs = json.loads(rep_path.read_text()) if rep_path.exists() else {}
    grouped = {t: [] for t in TEACHERS}; digest = hashlib.sha256()
    for r in rows:
        if r['cap'] != cap: continue
        key = r['teacher']+'__'+r['id']; reasoning, content = r['reasoning'], r['content']; fixed = False
        if not (reasoning.strip() or content.strip()):
            if key not in repairs: raise ValueError('Needs repaired text: '+key)
            reasoning, content = repairs[key].get('reasoning') or '', repairs[key].get('content') or ''; fixed = True
        assert reasoning.strip() or content.strip(), key
        msgs = ([{'role':'system','content':r['system']}] if r['system'] else [])+[{'role':'user','content':r['user']}]
        asst = {'role':'assistant','content':content}
        if reasoning: asst['thinking'] = reasoning  # GPT-OSS template uses 'thinking', not Gemma's 'reasoning'.
        prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs+[asst], tokenize=False, add_generation_prompt=False)
        assert full.startswith(prefix) and (not reasoning or reasoning in full[len(prefix):]), key
        pre = tok.encode(prefix, add_special_tokens=False); ids = tok.encode(full, add_special_tokens=False)
        assert ids[:len(pre)] == pre and len(ids) > len(pre)+3, key
        tail = ids[len(pre):]; hdr = tok.encode('<|channel|>'+('analysis' if reasoning else 'final')+'<|message|>', add_special_tokens=False)
        assert tail[:len(hdr)] == hdr, key
        # An overlong prompt must not eat the entire teacher response. Only in that case, trim its left side.
        keep = len(pre) if len(pre)+len(hdr)+1 <= MAXLEN else MAXLEN-min(128,len(tail))
        selected = (pre[-keep:]+tail)[:MAXLEN]; ntok = len(selected)-keep; assert ntok > len(hdr), key
        digest.update(json.dumps([key,selected,keep], separators=(',',':')).encode())
        grouped[r['teacher']].append((selected,keep,dict(id=r['id'],n_tok=ntok,n_prefix=keep,n_full_response=len(tail),prefix_dropped=len(pre)-keep,truncated=ntok<len(tail),repaired=fixed,reasoning=bool(reasoning))))
    for t, items in grouped.items(): assert len(items)==len({x[2]['id'] for x in items})==60, (t,cap,len(items))
    return grouped, digest.hexdigest()

def weightmap(path):
    conf=json.loads((path/'config.json').read_text()); assert not conf.get('quantization_config')
    return json.loads((path/'model.safetensors.index.json').read_text())['weight_map']

def validate_and_delta(model,parent,child):
    pp,cp=locate(parent),locate(child); pw,cw=weightmap(pp),weightmap(cp); state=model.state_dict(); assert set(pw)==set(cw)==set(state)
    # Compare runtime vs disk for *every* parameter, including square expert down matrices (shape alone is insufficient).
    # Compare indexed square expert tiles against both possible student orientations on all layers, not only the scored matrix.
    orient=[]; step={}; n_parent={}; deltas={}; shapes={}
    for key,p in state.items():
        with safe_open(pp/pw[key],framework='pt') as sf, safe_open(cp/cw[key],framework='pt') as cf:
            sl,cl=sf.get_slice(key),cf.get_slice(key); sh=sl.get_shape(); assert sh==cl.get_shape()==list(p.shape),key
            assert sl.get_dtype()==cl.get_dtype()=='BF16' and p.dtype == torch.bfloat16,key
            raw=sf.get_tensor(key).to(DVC); assert torch.equal(p,raw), ('nonzero parent self-delta', key)
            if key.endswith('mlp.experts.gate_up_proj'): assert sh == [32,2880,5760]
            if key.endswith('mlp.experts.down_proj'):
                assert sh == [32,2880,2880]; src=raw[:,:32,64:96].float(); direct=cl[:,:32,64:96].to(DVC).float(); trans=cl[:,64:96,:32].to(DVC).float().transpose(1,2)
                a,b=float((src-direct).norm()),float((src-trans).norm()); assert a < 0.2*b,(key,a,b)
                orient.append(dict(key=key,direct_l2=a,transposed_l2=b))
            if key in NAMES:
                parts=[]; psq=dsq=0.; x=raw.flatten(); y=cf.get_tensor(key).to(DVC).flatten()
                for lo in range(0,x.numel(),2**22):
                    u=x[lo:lo+2**22].float(); d=y[lo:lo+2**22].float()-u; parts.append(d); psq+=float(u.square().sum()); dsq+=float(d.square().sum())
                deltas[key]=torch.cat(parts); step[key]=dsq; n_parent[key]=psq; shapes[key]=sh
            del raw
    assert set(deltas)==set(NAMES) and len(orient)==24
    delta=torch.cat([deltas[k] for k in NAMES]); dn=math.sqrt(sum(step.values())); pn=math.sqrt(sum(n_parent.values())); assert 0 < dn/pn < 0.3
    return delta, dict(parent_snapshot=str(pp),child_snapshot=str(cp),parent_self_delta_l2=0.,parent_self_delta_max=0.,n_self_checked=len(state),orientation_checks=orient,parameter_shapes=shapes,delta_l2=dn,parent_l2=pn,relative_step=dn/pn,delta_l2_sq_by_param=step,parent_l2_sq_by_param=n_parent)

def batches(items):
    batch=[]
    for item in sorted(items,key=lambda r:len(r[0])):
        if batch and (len(batch)+1)*len(item[0])>BUDGET: yield batch; batch=[]
        batch.append(item)
    if batch: yield batch

def mean_gradient(model,params,items,t,cap):
    acc=[torch.zeros(p.shape,device=DVC,dtype=torch.float32) for p in params]; ntok=0; total_nll=0.
    start=time.monotonic()
    for batch in batches(items):
        length=max(len(row[0]) for row in batch); x=torch.full((len(batch),length),199999,dtype=torch.long); y=torch.full_like(x,-100)
        for i,(seq,pre,_) in enumerate(batch):
            x[i,:len(seq)]=torch.tensor(seq); y[i,pre-1:len(seq)-1]=x[i,pre:len(seq)]
            ntok += len(seq)-pre
        x=x.to(DVC); y=y.to(DVC)
        # Strictly right-padded causal sequences: pad keys lie after every scored query.
        h=model.model(input_ids=x,use_cache=False).last_hidden_state
        keep=y!=-100; logits=model.lm_head(h[keep]); loss=F.cross_entropy(logits.float(),y[keep],reduction='sum'); total_nll+=float(loss.detach())
        grad=torch.autograd.grad(loss,params)
        for a,g in zip(acc,grad): a.add_(g)
        del grad,g,loss,logits,h,x,y
    assert ntok==sum(x[2]['n_tok'] for x in items) and math.isfinite(total_nll)
    g=torch.empty(sum(a.numel() for a in acc),dtype=torch.float32); pos=0
    for a in acc:
        g[pos:pos+a.numel()].copy_(a.view(-1).div_(-ntok)); pos+=a.numel()
    stat=dict(teacher=t,cap=cap,nex=len(items),ntok=ntok,mean_nll=total_nll/ntok,elapsed_s=time.monotonic()-start,items=[x[2] for x in items]); return g,stat

def score_cap(grads,delta,norm):
    # FP32 GEMM, no TF32; centered norms from the actual centered vectors, not a cancellation-prone difference.
    dot=torch.zeros(2,8,device=DVC,dtype=torch.float64); sq=torch.zeros_like(dot)
    for lo in range(0,delta.numel(),2**20):
        hi=lo+2**20; gs=torch.stack([g[lo:hi] for g in grads]).to(DVC); d=delta[lo:hi]
        for i in range(2):
            dot[i]+=gs@d; sq[i]+=gs.square().sum(1)
            if i==0: gs-=gs.mean(0)
    scores=dot/(sq.sqrt()*norm); assert torch.isfinite(scores).all(); return scores.tolist(),dot.tolist(),sq.sqrt().tolist()

def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='5'; torch.set_num_threads(12); torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest'); OUT.mkdir(exist_ok=True,parents=True)
    rows=load_texts(None); tokpath=locate('9e85d3'); tok=AutoTokenizer.from_pretrained(tokpath,local_files_only=True)
    for s in STAGES:
        parent,child=s['parent'],s['child']; dest=OUT/f'score_O21_{child}.json'
        if dest.exists(): continue
        start=time.monotonic(); pp=locate(parent); print('LOADING',parent,'->',child,flush=True)
        model=AutoModelForCausalLM.from_pretrained(pp,dtype=torch.bfloat16,device_map={'':0},use_kernels=False,local_files_only=True,attn_implementation='eager',experts_implementation='grouped_mm').eval().requires_grad_(False)
        delta,check=validate_and_delta(model,parent,child); params=[model.get_parameter(n).requires_grad_(True) for n in NAMES]; print('VALIDATED',parent,len(params),delta.numel(),'relative',check['relative_step'],flush=True)
        out=dict(family='O21',parent=parent,child=child,**check,parameter_names=NAMES,parameter_count=delta.numel(),sources=[],raw=[],contrast=[],source_stats=[],cap_provenance={},maxlen=MAXLEN,tokenizer_snapshot=str(tokpath),template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(),torch_version=torch.__version__,transformers_version=transformers.__version__,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),device=torch.cuda.get_device_name(0),batch_token_budget=BUDGET,recipe='Harmony thinking + content if reasoning exists, otherwise content only. Causal CE sum on assistant suffix including channel markers. Negative FP32 sum of native BF16 gradients divided by supervised token count. Contrast subtracts 8-teacher mean within capability, then cosine with child minus parent. No quantization/TF32. Long sequences right-truncated at 1024; left-trim prefix only if zero substantive completion tokens would remain.')
        for cap in CAPS:
            cache=OUT/f'o21_cap_{child}_{cap}.json'
            if cache.exists(): obj=json.loads(cache.read_text())
            else:
                grouped,digest=render(tok,rows,cap); grads=[]; stats=[]
                for t in TEACHERS:
                    g,st=mean_gradient(model,params,grouped[t],t,cap); grads.append(g); stats.append(st); del g
                    print('SOURCE',child,t,cap,'n',st['nex'],'ntok',st['ntok'],'seconds',round(st['elapsed_s'],1),flush=True)
                (raw,con),dot,norm=score_cap(grads,delta,check['delta_l2']); del grads
                obj=dict(raw=raw,contrast=con,dot=dot,gradient_norm=norm,stats=stats,tokenized_sha256=digest); dump(cache,obj); print('CAP_DONE',child,cap,flush=True)
            out['sources'].extend([[t,cap] for t in TEACHERS]); out['raw']+=obj['raw']; out['contrast']+=obj['contrast']; out['source_stats']+=obj['stats'];out['cap_provenance'][cap]={k:obj[k] for k in ['tokenized_sha256','dot','gradient_norm']}
        assert len(out['sources'])==32 and sum(st['nex'] for st in out['source_stats'])==1920
        out['elapsed_s']=time.monotonic()-start; out['peak_allocated_gib']=torch.cuda.max_memory_allocated()/2**30; dump(dest,out); print('STAGE_DONE',parent,child,'seconds',round(out['elapsed_s']),flush=True)
        del delta,params,model; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    print('O21_DONE',flush=True)

if __name__=='__main__': run()
