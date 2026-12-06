#!/usr/bin/env python3
"""Masked Adam energy profiles on all native O21 experts. Run after wdir as a separate process:
  cd ~/wg && CUDA_VISIBLE_DEVICES=$GPU /home/team06/model-genealogy/.venv/bin/python -u agents/ThinkWeight/wprof_train.py $id

One endpoint, its own tokenizer/decoder, and the same 13 matched text sources as wdir.
Entire 48 expert matrices restored; one complete native block from each of 16 output
strata per expert/tensor sampled uniformly before training. Train only this fixed mask.
Both folds independently take 2 real Adam steps; folds/capabilities/sources reset to
the same origin. No external directions, labels, endpoint LP or other profiles used.
"""
import argparse
import fcntl
import json
import os
import tempfile
import time
from pathlib import Path

import wdir_train as wd
import numpy as np
import torch

rw = wd.rw
CAPS, SOURCES = wd.CAPS, wd.SOURCES
PROJS = ('down_proj', 'gate_up_proj')
NL, NE, NB, NW = 24, 32, 16, 32
DIMS = (NL, 2, NE, NB, NW)  # internal tensor-major layout, contiguous lanes of a native block
GROUP = (NL, NE, 2)
TRACE = (0, 1, 2)
SEED = 220021
VERSION = 'wprof-native-all-v1'
TRACES = ('trace_fp32_sq', 'trace_bf16_sq', 'trace_grid_sq', 'trace_delta_grid_sq')


def sample(model):
    rng = np.random.default_rng(SEED)
    params, indices = [], []
    ids = np.empty(DIMS[:-1], dtype=np.int32)
    weights = []
    for l in range(NL):
        for j, proj in enumerate(PROJS):
            p = model.get_parameter(f'model.layers.{l}.mlp.experts.{proj}')
            ne, ni, no = p.shape
            if (ne, ni, no) != (NE, 2880, 2880*(j+1)) or p.dtype != torch.bfloat16 or not p.is_cuda:
                raise ValueError(('unexpected dense native parameter', l, proj, p.shape, p.dtype))
            # 1 of (I/32)*(O/16) blocks drawn in each (expert,column-stratum).
            g = rng.integers(ni//NW, size=(NE,NB), dtype=np.int32)
            col = np.arange(NB, dtype=np.int32)*(no//NB) + rng.integers(no//NB, size=(NE,NB), dtype=np.int32)
            ids[l,j] = g*no + col  # decoder block within expert: input-group*O + output-column
            dev = p.device
            e = torch.arange(NE, device=dev)[:, None, None]
            i = torch.as_tensor(g, device=dev).long()[:, :, None]*NW + torch.arange(NW, device=dev)
            o = torch.as_tensor(col, device=dev).long()[:, :, None]
            params.append(p)
            indices.append((e,i,o))
            if l == 0:
                weights.append((ni//NW)*(no//NB))
    return params, indices, ids.transpose(0,2,1,3), np.array(weights, dtype=np.float64)


@torch.no_grad()
def gather(params, idx):
    return torch.stack([p[q] for p,q in zip(params,idx,strict=True)]).reshape(DIMS)


@torch.no_grad()
def mirror(params, idx, live):
    for p,q,m in zip(params, idx, live.flatten(0,1), strict=True):
        p[q] = m


class Grid:
    """Exact same native TRT block kernel, packing 64 independent *complete* sampled blocks/tile."""
    def __init__(self):
        self.tables = rw.tables()
        n = int(np.prod(DIMS[:-1]))//64
        self.stat = torch.empty((n,8), dtype=torch.int32, device='cuda')
        self.energy = torch.empty(n, dtype=torch.float32, device='cuda')

    def decode(self, w):
        # Storage: tile, output block, 32 input lanes. The transpose is a stride view:
        # the decoder sees [tile,input=32,output=64] and always votes along native input.
        if w.shape != DIMS or w.dtype != torch.bfloat16 or not w.is_contiguous():
            raise ValueError('packed native block layout')
        x = w.clone().view(-1,64,NW).transpose(1,2)
        n = x.shape[0]
        rw._restore[(n,)](x.view(torch.int16), *self.tables, self.stat, self.energy, 64, NW, *x.stride(), num_warps=4)
        return x.transpose(1,2).view(DIMS)


def profile(v, ht):
    # Expand sample energies by their inverse block inclusion probability. Each output
    # band contributes its *part* of the total; summing the final band axis gives the
    # full group estimate. Counts and energies are *never* conditioned on decoder hits.
    return ((v.double().square().reshape(NL,2,NE,2,NB//2,NW).sum((-1,-2)) * ht[None,:,None,None])
            .permute(0,2,1,3).contiguous())


def put_bands(data, name, cell, bands):
    b = bands.cpu().numpy()
    data[name+'_by_band'][cell] = b
    data[name][cell] = b.sum(-1)


def allocate(tag, folds):
    cell = (2,len(CAPS),len(SOURCES))
    clock = (*cell,len(TRACE))
    data = dict(student=np.array(tag), caps=np.array(CAPS), sources=np.array(SOURCES), proj_names=np.array(PROJS),
                trace_steps=np.array(TRACE, dtype=np.int32), flags=np.full(cell, -1, dtype=np.int8),
                endpoint_sq=np.empty(GROUP), endpoint_sq_by_band=np.empty((*GROUP,2)), step_nll=np.zeros((*cell,2), np.float32))
    for name in ('trace_tokens','trace_input_tokens','trace_total_tokens'):
        data[name] = np.zeros(clock, dtype=np.int32)
    for name in TRACES:
        data[name] = np.zeros((*clock,*GROUP), dtype=np.float64)
        data[name+'_by_band'] = np.zeros((*clock,*GROUP,2), dtype=np.float64)
    for key, fun in [('fold_prompt_ids',lambda p:p[0]), ('prefix_lengths',lambda p:len(p[1])), ('target_lengths',lambda p:len(p[2][0]))]:
        data[key] = np.array([[[fun(p) for p in g] for g in f] for f in folds])
    return data


def atomic(dest, data):
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=dest.parent, prefix='.'+dest.stem+'.', suffix='.tmp', delete=False) as f:
            tmp = Path(f.name)
            np.savez_compressed(f, **data)
        os.replace(tmp, dest)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def extract(tag, dest):
    t0 = time.monotonic()
    if torch.cuda.device_count() != 1:
        raise ValueError('one assigned H100/device per process')
    torch.manual_seed(SEED)
    path, = Path(rw.fwd.HUB).glob(f'models--henryac--{tag}*/snapshots/*')
    cfg = json.loads((path/'config.json').read_text())
    if cfg.get('model_type') != 'gpt_oss' or cfg.get('quantization_config') or cfg['num_hidden_layers'] != NL:
        raise ValueError('requires native dense O21')
    tok = wd.AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    chosen = wd.examples(tok)
    folds = [[chosen[c][f::2][:2] for c in CAPS] for f in range(2)]
    data = allocate(tag, folds)
    model, info = wd.AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={'':'cuda:0'},
        attn_implementation='eager', experts_implementation='grouped_mm', use_kernels=False,
        local_files_only=True, trust_remote_code=False, output_loading_info=True)
    for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
        if info.get(k):
            raise ValueError((k,info[k]))
    model.eval().requires_grad_(False)
    params, idx, data['native_block_ids'], weights = sample(model)
    ht = torch.as_tensor(weights, device='cuda')
    data['ht_weight_by_proj'] = weights
    with torch.no_grad():
        raw = gather(params,idx)
        restore = rw.restore(model,path)  # in-place, all 48; includes native disk tile parity checks
        origin = gather(params,idx)
        expected, accepted, *_ = wd.nb.decode(wd.words(raw).reshape(-1,NW))
        # All 786432 sampled coordinates, including abstentions/zeros, against CPU rules.
        np.testing.assert_array_equal(wd.words(origin), expected.reshape(DIMS))
        grid = Grid()
        if not torch.equal(grid.decode(raw).view(torch.int16), origin.view(torch.int16)):
            raise ValueError('packed sampled-block decoder differs from full tensor restore')
        origin32 = origin.float()
        baseline_grid = origin32 - grid.decode(origin).float()
        r = raw.float() - origin32
        np.testing.assert_array_equal((r+origin32).cpu().numpy(), raw.float().cpu().numpy())
        put_bands(data, 'endpoint_sq', Ellipsis, profile(r, ht))
        base = profile(baseline_grid,ht).cpu().numpy()
        data['trace_grid_sq_by_band'][:,:,:,0] = base
        data['trace_grid_sq'][:,:,:,0] = base.sum(-1)
        data['sample_accepted_count'] = accepted.reshape(DIMS).sum((-1,-2)).transpose(0,2,1)
        data['sample_nonzero_count'] = (r!=0).sum((-1,-2)).permute(0,2,1).cpu().numpy()
        data['full_endpoint_sq_by_tensor'] = np.array([[restore['tensors'][f'model.layers.{l}.mlp.experts.{proj}']['edit_l2_squared'] for proj in PROJS] for l in range(NL)])
        if not np.isfinite(data['endpoint_sq']).all() or not data['endpoint_sq'].sum() > 0:
            raise ValueError('endpoint sample has no usable energy; no reselection')
        del raw, expected, accepted, r
    print(f'WPROF_ORIGIN {tag} K={origin.numel()} full_native={len(params)} '
          f'HT_endpoint={data["endpoint_sq"].sum():.8g} setup_s={time.monotonic()-t0:.1f}', flush=True)

    # Only decoder block wrappers need training=True for checkpointing. All descendants
    # remain in eval mode (attention dropout disabled); no caches, RNG or router noise.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    for layer in model.model.layers:
        if not layer.gradient_checkpointing:
            raise RuntimeError('nonreentrant decoder-layer checkpointing was not enabled')
        layer.training = True
    # Full native autograd GEMMs, sparse *retained* gradients. One post-accumulate
    # hook per leaf gathers the selected words and immediately releases that dense grad.
    # Do not step in the hook: backward/checkpoint replays still require OLD weights.
    grad = torch.empty_like(origin32)
    grad_views = grad.flatten(0,1)
    seen = set()
    def make_hook(k):
        def capture(p):
            if k in seen or p.grad is None:
                raise RuntimeError('duplicate or missing leaf grad')
            grad_views[k].copy_(p.grad[idx[k]])
            p.grad = None
            seen.add(k)
        return capture
    hooks = [p.requires_grad_(True).register_post_accumulate_grad_hook(make_hook(k)) for k,p in enumerate(params)]
    for f, fold in enumerate(folds):
        for c, group in enumerate(fold):
            for s in range(len(SOURCES)):
                cell = (f,c,s)
                with torch.no_grad():
                    mirror(params,idx,origin)
                    if not torch.equal(gather(params,idx).view(torch.int16), origin.view(torch.int16)):
                        raise RuntimeError('failed common-origin reset')
                master = torch.nn.Parameter(origin32.clone())
                opt = torch.optim.Adam([master], lr=wd.LR, betas=(.9,.999), eps=1e-8, weight_decay=0, foreach=False, fused=False)
                nt = total = 0
                for step, (_, pre, texts) in enumerate(group,1):
                    ans = texts[s]
                    x = torch.tensor([pre+ans],device='cuda')
                    h = model.model(input_ids=x[:,:-1], use_cache=False).last_hidden_state
                    logits = model.lm_head(h[0,-len(ans):])
                    loss = torch.nn.functional.cross_entropy(logits.float(), x[0,-len(ans):])
                    seen.clear()
                    loss.backward()
                    if len(seen) != len(params) or any(p.grad is not None for p in params):
                        raise RuntimeError(('missing sample or retained full gradient',len(seen)))
                    with torch.no_grad():
                        if not torch.isfinite(loss) or not torch.isfinite(grad).all():
                            raise ValueError(('nonfinite backward',cell,step))
                        data['step_nll'][cell+(step-1,)] = loss.item()
                        del h, logits, loss
                        master.grad = grad
                        opt.step()
                        live = master.bfloat16()
                        mirror(params,idx,live)
                        observed = gather(params,idx)
                        if not torch.equal(live.view(torch.int16), observed.view(torch.int16)):
                            raise RuntimeError('BF16 live update mismatch')
                        detected = observed.float() - grid.decode(observed).float()
                        k = cell+(step,)
                        for name,v in zip(TRACES,(master-origin32, observed.float()-origin32, detected, detected-baseline_grid),strict=True):
                            put_bands(data,name,k,profile(v,ht))
                        nt += len(ans)
                        total += x.numel()
                        data['trace_tokens'][k] = nt
                        data['trace_total_tokens'][k] = total
                        data['trace_input_tokens'][k] = total-step
                if not data['trace_fp32_sq'][cell+(-1,)].sum() > 0:
                    raise ValueError(('empty trained panel',cell))
                data['flags'][cell] = 0
            print(f'WPROF_GROUP {tag} half={f} cap={CAPS[c]} complete_sources={len(SOURCES)} elapsed_s={time.monotonic()-t0:.1f}', flush=True)
    for h in hooks:
        h.remove()
    if np.any(data['flags']) or not all(np.isfinite(data[k]).all() for k in TRACES):
        raise RuntimeError('incomplete/nonfinite panel')
    if np.any(data['trace_tokens'][...,-1] != data['target_lengths'].sum(-1)[...,None]):
        raise RuntimeError('unbalanced training target counts')
    data['meta_json'] = np.array(json.dumps(dict(status='complete', schema=VERSION, endpoint=tag,
        restore_scope='all 24 layers, full native experts.down_proj and experts.gate_up_proj, no other tensors restored',
        optimizer='fresh FP32 masters and Adam state per half/cap/source; 2 actual steps; BF16 mirror after each',
        lr=wd.LR, betas=[.9,.999], epsilon=1e-8, restore=restore, seed=SEED,
        mask='16 equal output strata per expert/layer/proj; draw one uniform native 32-lane input block and output column per stratum',
        units='All *_sq energies are sums of squared differences in weight units. HT factor (I/32)*(O/16) applied exactly once to sampled energies. Bands partition columns into lower/upper half and sum exactly to total. Dynamic gradients arise under masked, not full-parameter, training.',
        trace='endpoint_sq=W-decoded_W energy. FP32/BF16 from actual trained master/live minus common origin; grid_sq=live-decoded(live); delta_grid_sq subtracts measured step-0 grid residual before squaring. No row filtering.',
        axes='[half,cap,source,step,layer,expert,proj,(output-band)] for traces; endpoint [layer,expert,proj,(output-band)]; block IDs [layer,expert,proj,output-stratum] within expert',
        counts='trace_tokens=supervised teacher-text tokens only; trace_total_tokens=prefix+target; trace_input_tokens=actual model positions forwarded (subtract end token per step)',
        prompts='first two distinct matched prompts per wdir fold/cap; all 13 sources receive same prefix, target positions/count, and order within fold',
        teachers=wd.TEACHERS, outsiders=wd.OUTSIDERS, precision='BF16 weights/leaf grads, FP32 masters/Adam, squared energies summed in FP64',
        backend='grouped_mm, eager attention; nonreentrant per-layer checkpointing; 48 post_accumulate_grad hooks',
        device=torch.cuda.get_device_name(), torch=str(torch.__version__), transformers=rw.hf_version, triton=rw.triton.__version__,
        seconds_before_save=time.monotonic()-t0, peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30),allow_nan=False))
    atomic(dest,data)
    print('WPROF_DONE',tag,dest,dest.stat().st_size,f'{time.monotonic()-t0:.1f}s',flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('student',choices=rw.ORDER)
    a = ap.parse_args()
    rw.OUT.mkdir(parents=True,exist_ok=True)
    dest = rw.OUT/f'profvec_{a.student}.npz'
    with dest.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if dest.exists():
            with np.load(dest,allow_pickle=False) as z:
                meta = json.loads(z['meta_json'].item())
                if meta.get('schema')!=VERSION or meta.get('endpoint')!=a.student or meta.get('status')!='complete' or np.any(z['flags']):
                    raise ValueError(f'invalid existing output; not overwriting {dest}')
            print('WPROF_SKIP_COMPLETE',dest,flush=True)
        else:
            extract(a.student,dest)


if __name__=='__main__':
    main()
