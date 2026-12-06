"""Native Gemma4-31B parent gradients for G31 StepName. Run with G31_run.sh."""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers

A = Path(__file__).resolve().parent
R = A.parents[1] / 'results' / 'StepNameX'
sys.path.insert(0, str(A.parent / 'FuncGrad'))
import fg

EDGES = {'f1321c': ['fc7a68', '13b7fe', 'f1a05b'], 'f1a05b': ['d3b383'], 'd3b383': ['379dbc'], '13b7fe': ['7713b7'], '7713b7': ['bf24be']}
CAPS = ['IF', 'reasoning', 'math', 'agentic']
ATT = [6, 19, 34, 53]
NAMES = sorted([f'layers.{i}.self_attn.{k}_proj.weight' for i in ATT for k in ['q', 'k']] + ['layers.42.mlp.down_proj.weight'])
PREFIX = 'model.language_model.'
MAXLEN = 1024
BATCH_TOKENS = 2048
CHUNK = 128


def snap(repo):
    ps = list(Path(fg.HUB).glob(f'models--henryac--{repo}*/snapshots/*'))
    assert len(ps) == 1, ps
    return ps[0]


def dump(path, obj):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + '\n'); tmp.replace(path)


def panel(tok, cap):
    patches = A / 'repairs.json'; patches = json.loads(patches.read_text()) if patches.exists() else {}
    rows = [r for r in fg.load_texts() if r['cap'] == cap]; cells = collections.defaultdict(list)
    repaired = []
    for r in rows:
        key = f"{r['teacher']}__{r['id']}"
        if not (r['content'].strip() or r['reasoning'].strip()):
            if key not in patches:
                raise ValueError('Missing payload repair: ' + key)
            r.update({k: patches[key].get(k) or '' for k in ('reasoning','content')}); repaired.append(key)
        assert r['content'].strip() or r['reasoning'].strip(), key
        v = 'rc' if r['reasoning'] else 'c'
        e = fg.encode(tok,r,v,tok.convert_tokens_to_ids('<channel|>'),1 << 30)
        assert e is not None and 0 < e['n_pre'] < min(MAXLEN,len(e['ids'])), key
        ids = e['ids']; truncated = len(ids) > MAXLEN
        cells[r['teacher']].append(dict(id=r['id'], ids=ids[:MAXLEN], npre=e['n_pre'], full_len=len(ids), truncated=truncated, variant=v, repaired=key in repaired))
    assert len(cells) == 8 and all(len(es) == len({e['id'] for e in es}) == 60 for es in cells.values())
    return cells


def batches(es):
    batch = []
    for e in sorted(es, key=lambda e: len(e['ids'])):
        if batch and (len(batch)+1)*(len(e['ids'])-1)>BATCH_TOKENS:
            yield batch; batch=[]
        batch.append(e)
    if batch: yield batch


def evaluate_batch(model, core, params, es, acc):
    # Right padding cannot affect preceding tokens under either native causal attention mask.
    inp = torch.nn.utils.rnn.pad_sequence([torch.tensor(e['ids'][:-1]) for e in es],batch_first=True,padding_value=0).cuda()
    h = core(input_ids=inp, use_cache=False).last_hidden_state
    target = torch.tensor([t for e in es for t in e['ids'][e['npre']:]],device='cuda')
    hvalid = torch.cat([h[i,e['npre']-1:len(e['ids'])-1] for i,e in enumerate(es)])
    assert hvalid.shape[0] == target.numel()
    dh = torch.empty_like(hvalid); total = torch.zeros((), device='cuda',dtype=torch.float64)
    # Backprop each disjoint piece of the exact native softcapped, full-vocab head; no sampled logits.
    for hh, y, d in zip(hvalid.detach().split(CHUNK),target.split(CHUNK),dh.split(CHUNK),strict=True):
        hh = hh.requires_grad_(True); logits = model.lm_head(hh); cap = core.config.final_logit_softcapping
        loss = F.cross_entropy(((logits / cap).tanh() * cap).float(),y,reduction='sum')
        d.copy_(torch.autograd.grad(loss,hh)[0]); total += loss.detach()
    for s,g in zip(acc, torch.autograd.grad(hvalid, params, grad_outputs=dh), strict=True): s.add_(g)
    return total.item(),target.numel()


def write_mean(directory, src, stats, acc):
    fp = directory / (src + '.npy'); tmp = directory / (src + '.part.npy')
    m = np.lib.format.open_memmap(tmp, mode='w+', dtype='float32', shape=(sum(a.numel() for a in acc),))
    off=0
    for a in acc:
        assert torch.isfinite(a).all().item(), src
        a.div_(-stats['ntok'])   # mean descent direction, not positive NLL gradient
        n=a.numel(); m[off:off+n] = a.view(-1).cpu().numpy(); off+=n
    m.flush(); del m; tmp.replace(fp); dump(directory / (src+'.json'),stats)


def run_grad(parent):
    assert os.environ['CUDA_VISIBLE_DEVICES'] in {'5','6','7'} and torch.cuda.device_count()==1
    directory=R / f'G31_grads_{parent}'; directory.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic(); ps=snap(parent); tok=AutoTokenizer.from_pretrained(ps,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(ps,dtype=torch.bfloat16,device_map={'':'cuda:0'},use_kernels=False,local_files_only=True).eval()
    core=getattr(model.model,'language_model',model.model); cfg=core.config
    assert len(core.layers)==60 and cfg.final_logit_softcapping==30 and cfg.attention_dropout==0 and cfg.num_kv_shared_layers==0 and cfg.hidden_size_per_layer_input==0
    assert model.lm_head.weight.data_ptr()==core.embed_tokens.weight.data_ptr()
    model.requires_grad_(False); params=[core.get_parameter(n).requires_grad_(True) for n in NAMES]
    # Keep native blocks in eval, cache disabled. Replay differentiable blocks with non-reentrant checkpointing.
    def wrapped(fn):
        def f(*args,**kwargs): return checkpoint(fn,*args,**kwargs,use_reentrant=False,preserve_rng_state=False)
        return f
    for block in core.layers[min(ATT):]: block.forward=wrapped(block.forward)
    meta=dict(parent=parent,snapshot=ps.name,config_sha256=hashlib.sha256((ps/'config.json').read_bytes()).hexdigest(),template_sha256=hashlib.sha256((ps/'chat_template.jinja').read_bytes()).hexdigest(),model_class=type(model).__name__,text_class=type(core).__name__,attn=cfg._attn_implementation,torch=torch.__version__,transformers=transformers.__version__,parameter_names=[PREFIX+n for n in NAMES],shapes=[list(p.shape) for p in params],parameter_count=sum(p.numel() for p in params),maxlen=MAXLEN,batch_padded_token_budget=BATCH_TOKENS,loss_chunk_tokens=CHUNK,dtype='native bfloat16 model; float32 summed gradients and on-disk descent; float64 score reductions',loss='template longest common prefix, response only including turn terminator if retained; native softcapped full-vocabulary cross entropy; token-weighted',checkpoint='native decoder layers 6:60, non-reentrant; eval; no KV cache',source='FuncGrad native c/rc rendering; StepNameX payload repairs only for empty records')
    metapath=directory/'meta.json'
    if metapath.exists(): assert json.loads(metapath.read_text())==meta
    else: dump(metapath,meta)
    print('PARENT_READY',parent,meta['parameter_count'],round(time.monotonic()-t0,1),flush=True)
    for cap in CAPS:
        cells=panel(tok,cap)
        for teacher, es in sorted(cells.items()):
            src=f'{teacher}__{cap}'; fp=directory/(src+'.json')
            h=hashlib.sha256(json.dumps([(e['id'],e['npre'],e['ids']) for e in es],separators=(',',':')).encode()).hexdigest()
            if fp.exists():
                assert json.loads(fp.read_text())['input_sha256']==h and (directory/(src+'.npy')).exists();continue
            acc=[torch.zeros_like(p,dtype=torch.float32,requires_grad=False) for p in params]; loss=0.; ntok=0
            for batch in batches(es):
                val,n=evaluate_batch(model,core,params,batch,acc);loss+=val;ntok+=n
            assert ntok==sum(len(e['ids'])-e['npre'] for e in es) and math.isfinite(loss)
            stats=dict(teacher=teacher,cap=cap,nex=len(es),ntok=ntok,mean_nll=loss/ntok,sum_nll=loss,input_sha256=h,ntruncated=sum(e['truncated'] for e in es),ntok_dropped=sum(e['full_len']-len(e['ids']) for e in es),nrepaired=sum(e['repaired'] for e in es),max_cuda_alloc_GiB=torch.cuda.max_memory_allocated()/2**30,examples=[{k:v for k,v in e.items() if k!='ids'}|{'ntok':len(e['ids'])-e['npre']} for e in es])
            write_mean(directory,src,stats,acc); del acc
            print('SOURCE_DONE',parent,src,ntok,round(time.monotonic()-t0,1),round(stats['max_cuda_alloc_GiB'],2),flush=True)
    print('GRAD_DONE', parent,flush=True)


if __name__=='__main__':
    import fcntl
    ap=argparse.ArgumentParser();ap.add_argument('parent',choices=EDGES);a=ap.parse_args()
    if a.parent=='13b7fe' and os.environ['CUDA_VISIBLE_DEVICES']!='5': sys.exit(0)
    with (R/f'G31_{a.parent}.lock').open('w') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: sys.exit(0)
        if len(list((R/f'G31_grads_{a.parent}').glob('*__*.json')))!=32: run_grad(a.parent)
