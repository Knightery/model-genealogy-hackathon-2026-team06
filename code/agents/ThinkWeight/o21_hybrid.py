#!/usr/bin/env python3
"""O21 signed dyadic-residual probe: two public native dense BF16 GPT-OSS endpoints only.

Local project root -> scratch (not the node's Git checkout):
  bin/node-rsync -aR agents/ThinkWeight/{o21_hybrid,hybrid_grad}.py gnode:/home/team06/wg/
Node, after reserving one 80 GB H100, with GPU set to its allocated index:
  cd ~/wg && source env.sh && export CUDA_VISIBLE_DEVICES=${GPU:?reserve a GPU first}
  export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
  for id in 397bf0 5ea7dc; do timeout -k 5s 59m python agents/ThinkWeight/o21_hybrid.py score "$id" || exit; done
  python agents/ThinkWeight/o21_hybrid.py public
Optional CPU-only (on node with cache): 'gate 397bf0' or 'gate 5ea7dc'. Local CPU only:
  OPENBLAS_NUM_THREADS=1 .venv/bin/python agents/ThinkWeight/o21_hybrid.py toy
No launch/download/teacher generation needed for toy. GPU costs, if a gate passes: one
~42 GB BF16 model, 0.55 GB selected BF16 gradients plus runtime buffers; 384 singleton
forwards + last-block backwards, <=24,576 answer tokens/endpoint. The shell timeout
is a hard wall budget, not a timing claim. A timeout leaves an incomplete, unscorable run.

A necessary scalar alphabet for ordinary finite interior MXFP4 dequantization is
{0, ±2^e, ±1.5*2^e}. This is a union over possible scales, not a recovered 32-element
block codebook or proof of an MXFP4 origin. Work at the final dense expert down matrix.
Restrict to the interior 1.5 anchor: its two closest alternatives are 64 fine BF16 ULPs
away on either side. A displacement 1..4 ULPs from it puts the next alternative >=60
ULPs away; no midpoint, tie or binade ambiguity. At 2^e the lower/upper neighbors have
different endpoint exponents: omit these anchors rather than confounding sign with exponent.
Omit zero, exact matches, subnormals, infinities, NaNs and everything outside the window.
Only if the old word was THIS anchor and the move small does r=W-anchor represent the
update up to BF16 rounding. A smooth density, ordinary BF16 final roundoff, shared
optimizer drift or an optimizer restart does not by itself supply a teacher-specific sign.

Gate on two disjoint coordinate splits, vs SAME-student final-layer attention output.
Compare its shell mass after exact sign/exponent reweighting. Require excess in the
NONZERO 1..4 ULP shell as well as the exact+near core: a mixture of untouched grid
points and smooth background is not evidence for the off-grid sign. A fixed third split
alone supplies the score. The attention tensor is also scored as a matched null/negative
control; it is not an untouched O21 checkpoint. No unrelated weights, teachers' weights,
keys, deltas or existing parent gradients enter scoring. Ranking on same-prompt held-out
text cannot establish dequantization history, causation, chronology, dose, or training
membership. Alignment can vanish or reverse at an endpoint; curvature can cause spurious
alignment even with a formally nonzero randomization statistic. Fail closed.
"""
import argparse
import os
import re
import time

import numpy as np

import hybrid_grad as hg

IDS = {'397bf0':'397bf05a05d141c2a3460640ebe2f226','5ea7dc':'5ea7dcfd35dc4b9d82f3d8a801486928'}
NAMES = ('model.layers.23.mlp.experts.down_proj','model.layers.23.self_attn.o_proj.weight')
KINDS = ('expert','attention_placebo')
GATE_N, SCORE_N, NB = 131072, 262144, 32


def features(words):
    w = np.asarray(words, dtype=np.uint16)
    signed_exp = (w >> 7).astype(np.int32)
    exp = signed_exp & 255
    offset = (w & 127).astype(np.int32) - 64  # signed in the magnitude domain
    normal = (exp > 0) & (exp < 255)
    return signed_exp, offset, normal


def gate_fold(expert, attention):
    """Fractions among normal words on common support; zeros cannot drive enrichment."""
    def counts(words):
        e, off, ok = features(words)
        counts = lambda mask: np.bincount(e[mask], minlength=512)
        return counts(ok), counts(ok & (off == 0)), counts(ok & (abs(off) <= 4) & (off != 0))
    xc, xe, xn = counts(expert); yc, ye, yn = counts(attention)
    common = (yc >= 64) & (xc > 0); n = xc[common].sum()
    if not n:
        return dict(passed=False, reason='no common normal sign/exponent support')
    scale = xc[common] / yc[common]
    near, exact = xn[common].sum()/n, xe[common].sum()/n
    cn, ce = scale @ yn[common]/n, scale @ ye[common]/n
    core, cc = exact + near, ce + cn
    coverage = n / xc.sum()
    passed = (n >= 8192 and coverage >= .90 and cn <= .12 and ce <= .03 and
              near >= max(cn+.03, 1.5*cn) and core >= max(cc+.05, 2*cc))
    return dict(passed=bool(passed), support_normals=int(n), coverage=float(coverage),
                expert_exact=float(exact), expert_near_nonzero=float(near),
                matched_nonexpert_exact=float(ce), matched_nonexpert_near_nonzero=float(cn))


def pairs(words, block):
    """Disjoint adjacent pairs in random sample order within (expert/band, signed
    binade=anchor, |offset|). No sorting on sign/gradient. Keep opposite signs only.
    The returned order is arbitrary; signed d is r_i=-r_j in actual weight units.
    """
    e, offset, ok = features(words); dist = abs(offset)
    use = np.flatnonzero(ok & (dist >= 1) & (dist <= 4))
    key = (block.astype(np.int64)*512+e)*5 + dist
    order = use[np.argsort(key[use],kind='stable')]
    k = key[order]; start = np.r_[0, 1+np.flatnonzero(np.diff(k))]; idx = np.arange(len(k))
    pos = idx[(idx+1 < len(k)) & ((idx-start[np.searchsorted(start,idx,side='right')-1])%2 == 0)]
    i,j = order[pos],order[pos+1]; keep = (key[i]==key[j]) & (offset[i]==-offset[j]); i,j=i[keep],j[keep]
    d = np.ldexp(np.where(e[i]>=256,-offset[i],offset[i]).astype(np.float64), (e[i]&255)-127-7)
    return i,j,d,block[i]


def sample(path):
    import torch
    from safetensors import safe_open
    wm = hg.load(path/'model.safetensors.index.json')['weight_map']
    cfg = hg.load(path/'config.json')
    if cfg.get('quantization_config') or cfg.get('model_type') != 'gpt_oss':
        raise ValueError('expected native dense GPT-OSS, not packed MXFP4')
    gate_words, specs, support = [], [], []
    for k,name in enumerate(NAMES):
        with safe_open(path/wm[name], framework='pt', device='cpu') as f:
            w = f.get_tensor(name)
            if w.dtype != torch.bfloat16 or (k==0 and list(w.shape)!=[32,2880,2880]) or (k==1 and w.ndim != 2):
                raise ValueError((name,w.shape,w.dtype))
            ix = np.random.default_rng(401+k).choice(w.numel(),2*GATE_N+SCORE_N,replace=False)
            raw = w.reshape(-1).view(torch.int16)[torch.from_numpy(ix)].numpy().view(np.uint16)
            a,b,s = np.split(raw,[GATE_N,2*GATE_N]); gate_words.append((a,b)); sel = ix[2*GATE_N:]
            # Expert-major layout: block=e. Attention placebo: 32 contiguous output-row bands.
            block = sel // (w.numel()//w.shape[0]) * NB // w.shape[0]
            i,j,d,bl = pairs(s,block); ix2 = np.r_[sel[i],sel[j]]
            specs.append((ix2,np.r_[s[i],s[j]],d,bl)); counts=np.bincount(bl,minlength=NB)
            support.append(dict(pairs=len(d), pairs_by_block=counts.tolist(),
                                enough=bool(len(d)>=512 and (counts>=8).sum()>=20)))
    halves = [gate_fold(x,y) for x,y in zip(*gate_words,strict=True)]
    return specs, dict(halves=halves, matched_support=support, gate_passed=all(h['passed'] for h in halves)
                       and all(s['enough'] for s in support))


def load_native(path,specs):
    import torch
    import transformers as hf
    # StepNameX/o21_grad's native runtime. Do not import its tree/stages or load its
    # base/relatives. Check sampled direct disk orientation even for square expert axes.
    model,info=hf.AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map={'':0},
        use_kernels=False, local_files_only=True, trust_remote_code=False, attn_implementation='eager',
        experts_implementation='grouped_mm',output_loading_info=True)
    for k in ('missing_keys','mismatched_keys','unexpected_keys','error_msgs'):
        if info.get(k): raise ValueError((k,info[k]))
    model.eval().requires_grad_(False); params=[]; gather=[]
    for name,(ix,words,d,b) in zip(NAMES,specs,strict=True):
        p=model.get_parameter(name); idx=torch.as_tensor(ix,device='cuda')
        if p.dtype!=torch.bfloat16 or not np.array_equal(p.detach().reshape(-1)[idx].view(torch.int16).cpu().numpy(),words.view(np.int16)):
            raise ValueError('sample/loader orientation or BF16 mismatch: '+name)
        params.append(p.requires_grad_(True)); gather.append((idx,d,b))
    tok=hf.AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
    return model,tok,params,gather,dict(torch=str(torch.__version__),transformers=hf.__version__,class_name=type(model).__name__)


def pack(tok,p,answers):
    msgs=([{'role':'system','content':p['system']}] if p.get('system') else [])+[{'role':'user','content':p['user']}]
    prompt=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    if not prompt.endswith('<|start|>assistant'): raise ValueError('expected native Harmony assistant prefix')
    prompt=re.sub(r'Current date: \d{4}-\d{2}-\d{2}', 'Current date: 2026-12-05',prompt,count=1)
    # Force final channel. Header, system/user tokens and all end markers are NOT targets.
    prompt+='<|channel|>final<|message|>'; pre=tok.encode(prompt,add_special_tokens=False)
    targets=[]
    for ans in answers:
        ids=tok.encode(prompt+ans,add_special_tokens=False)
        if ids[:len(pre)]!=pre: raise ValueError('unexpected token straddle at Harmony message boundary')
        targets.append(ids[len(pre):])
    n=min(hg.MAX_ANSWER,*(len(a) for a in targets))
    if not 0<len(pre)<=hg.MAX_PREFIX or n<=0: raise ValueError(f'invalid prompt group {p["id"]}: {len(pre)=}, {n=}')
    return pre,[a[:n] for a in targets]


def project(model,params,gather,pre,ans):
    import torch
    x=torch.tensor([pre+ans],device='cuda')
    # Single causal sequence, no padding. Last n states of x[:-1] predict x[-n:].
    h=model.model(input_ids=x[:,:-1],use_cache=False).last_hidden_state
    logits=model.lm_head(h[0,-len(ans):]); loss=torch.nn.functional.cross_entropy(logits.float(),x[0,-len(ans):])
    grads=torch.autograd.grad(loss,params); out=[]
    for g,(idx,d,b) in zip(grads,gather,strict=True):
        a,z=np.split(g.reshape(-1)[idx].float().cpu().numpy().astype(np.float64),2)
        out.append(np.bincount(b,d*(z-a),minlength=NB)) # r_i*(-g_i)+r_j*(-g_j)
    return np.stack(out)


def summarize(blocks):
    # One permutation = reverse pair orientation together within each expert (or each
    # attention band), preserving ALL paired BF16 values, |r|, signed anchor & routing
    # group. Common random flips for all teachers, capabilities & prompt halves per arm.
    flips=hg.flip_table(NB); result={}
    for side,kind in enumerate(KINDS):
        folds=[]
        for block in blocks[:,side]:
            vals=hg.randomization(block.reshape(-1,NB),flips)
            folds.append({k:v.reshape(len(hg.CAPS),len(hg.TEACHERS)).tolist() for k,v in zip(('dot','z','p','pmax32'),vals)})
        result[kind]=folds
    return result


def run(tag,gate_only):
    for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY'): os.environ[k]='1'
    import torch
    path,=sorted((hg.HUB/('models--henryac--'+IDS[tag])/'snapshots').glob('*'))
    tic=time.monotonic(); specs,gate=sample(path)
    obj=dict(endpoint=tag,parameter_names=NAMES,gate=gate,passes=0,runtime='offline from selected checkpoint only')
    name='o21_'+('gate_' if gate_only else 'score_')+tag
    if gate_only or not gate['gate_passed']:
        hg.save(name,obj|dict(status='gate_only' if gate_only else 'abstain')); return
    hg.save(name,obj|dict(status='incomplete'))
    groups,eligible=hg.select_prompts(); model,tok,params,gather,versions=load_native(path,specs)
    block=np.zeros((2,2,len(hg.CAPS),len(hg.TEACHERS),NB)); manifest=[]
    for c,cap in enumerate(hg.CAPS):
        for k,(p,answers) in enumerate(groups[cap]):
            pre,targets=pack(tok,p,answers); fold=k//hg.NFOLD
            v=np.stack([project(model,params,gather,pre,a) for a in targets],axis=1) # arm x teacher x block
            v-=v.mean(axis=1,keepdims=True); block[fold,:,c]+=v/hg.NFOLD
            manifest.append(dict(id=p['id'],cap=cap,fold=fold,npre=len(pre),ntarget=len(targets[0]),
                                 prompt_signed_dots=v.sum(-1).tolist()))
        print('completed',tag,cap,flush=True)
    hg.save(name,obj|dict(status='scored',passes=len(manifest)*len(hg.TEACHERS),caps=hg.CAPS,teachers=hg.TEACHERS,
            versions=versions,metrics=summarize(block),manifest=manifest,eligible=eligible,null_draws=hg.DRAWS,
            elapsed_s=time.monotonic()-tic,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30))


def public():
    # First and only label access. Veto endpoint if any attention-placebo call passes.
    rows={}
    for tag,uid in IDS.items():
        obj=hg.load(hg.OUT/('hybrid_o21_score_'+tag+'.json'))
        if obj['endpoint']!=tag or obj['status'] not in ('abstain','scored'): raise ValueError('incomplete endpoint: '+tag)
        truth=hg.load(hg.ROOT/'data/keys'/(uid+'.json'))['ground_truth']
        row=dict(status=obj['status'],cells=32,positive_cells=sum(truth[c][t] for c in hg.CAPS for t in hg.TEACHERS),
                 calls=0,hits=0,false_calls=0); rows[tag]=row
        if obj['status']=='abstain': continue
        if not obj['gate']['gate_passed'] or tuple(obj['teachers'])!=hg.TEACHERS or tuple(obj['caps'])!=hg.CAPS: raise ValueError('protocol mismatch')
        selected={}
        for kind in KINDS:
            a,b=obj['metrics'][kind]; bycap={}
            for c,cap in enumerate(hg.CAPS):
                x=np.array(a['dot'][c]); y=np.array(b['dot'][c]); i=int(x.argmax()); t=hg.TEACHERS[i]
                called=bool(x[i]>0 and y[i]>0 and i==y.argmax() and (x==x.max()).sum()==(y==y.max()).sum()==1 and b['pmax32'][c][i]<=.025)
                bycap[cap]=dict(discovery_top=t, confirmation_top=hg.TEACHERS[int(y.argmax())], provisional_call=called,
                    public_positive=bool(truth[cap][t]),confirmation_pmax=b['pmax32'][c][i],
                    null_top1_chance=sum(truth[cap][s] for s in hg.TEACHERS)/len(hg.TEACHERS))
            selected[kind]=bycap
        veto=any(v['provisional_call'] for v in selected['attention_placebo'].values()); row.update(arms=selected,placebo_veto=veto)
        for r in selected['expert'].values():
            call=r['provisional_call'] and not veto; row['calls']+=int(call);row['hits']+=int(call and r['public_positive']);row['false_calls']+=int(call and not r['public_positive'])
    hg.save('o21_public',dict(endpoints=rows, scope='Same public key on both endpoints; not independent replication. No untouched O21 available.'))


def toy():
    # Synthetic mechanical + sign test, not a transformer. Directions are distinct
    # teacher means of a unit-variance Gaussian target loss; centering cancels W.
    rng=np.random.default_rng(23472); trials=32; n=32768; result={}
    for case in ('planted','unrelated_sign_on_grid','smooth','exact_plus_smooth'):
        gates=wins=det=0
        for _ in range(trials):
            e=120+rng.integers(2,size=n)+rng.integers(2,size=n)*256; anchor=(e<<7)+64
            null=(e<<7)+rng.integers(128,size=n); v=rng.choice([-1.,1.],(8,n)); band=rng.integers(NB,size=n)
            kick=rng.integers(0,5,size=n)*np.where(e>=256,-1,1)
            if case=='planted': x=anchor+kick*v[0]
            elif case=='unrelated_sign_on_grid': x=anchor+kick*rng.choice([-1,1],size=n)
            elif case=='smooth': x=(e<<7)+rng.integers(128,size=n)
            else: x=np.where(rng.random(n)<.7,anchor,null)
            x=x.astype(np.uint16); gates+=int(gate_fold(x,null.astype(np.uint16))['passed'])
            i,j,d,b=pairs(x,band); h=v+rng.normal(size=v.shape); h-=h.mean(0)
            blocks=np.stack([np.bincount(b,d*(z[i]-z[j]),minlength=NB) for z in h]); s,_,_,pm=hg.randomization(blocks,hg.flip_table(NB,511))
            wins+=int(s.argmax()==0);det+=int(pm[0]<=.025)
        result[case]=dict(trials=trials,one_fold_gate_pass=gates,ungated_named_top1=wins,ungated_named_maxT_025=det)
    hg.save('o21_toy',dict(scope='Synthetic known generator only. One gate population and one gradient split per trial.',seed=23472,top1_chance=.125,results=result)); print(result)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    modes=cli.add_subparsers(dest='cmd',required=True)
    for cmd in ('gate','score','public','toy'):
        p=modes.add_parser(cmd)
        if cmd in ('gate','score'): p.add_argument('tag',choices=tuple(IDS))
    a=cli.parse_args()
    if a.cmd=='toy': toy()
    elif a.cmd=='public': public()
    else: run(a.tag,a.cmd=='gate')
