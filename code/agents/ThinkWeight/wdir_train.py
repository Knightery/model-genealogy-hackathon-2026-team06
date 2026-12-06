#!/usr/bin/env python3
"""Train signed, masked Adam displacements at one isolated native O21 checkpoint.

On the node (orchestrator assigns one H100/process):
  cd ~/wg && CUDA_VISIBLE_DEVICES=$GPU /home/team06/model-genealogy/.venv/bin/python -u agents/ThinkWeight/wdir_train.py $id
No base, other endpoint, answer key, saved loss, or estimated stage/dose is read.
The candidate universe, optimizer, tensor, coordinate strata and prompt rule are fixed
before looking at the selected student's residual or any training gradient.

Only layer 20 experts.down_proj is natively restored, *in full*; everything else stays
at its endpoint value. Only the sampled coordinates may move. 104 independent fresh
8-step runs, each on 8 distinct prompts. The primary delta is a finite FP32 master
weight displacement, not a summed gradient or a BF16 endpoint difference. The BF16
projection participates in every forward. All 13 sources see identical prompt IDs,
target lengths, positions and order within each half/cap. No generation or padding.
"""
import argparse
import collections
import fcntl
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_HUB_DISABLE_TELEMETRY'):
    os.environ[key] = '1'

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

import o21_rewind as rw
import native_block as nb
from expert_replay import f32

CAPS = ('reasoning', 'math', 'IF', 'agentic')
TEACHERS = ('large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron')
OUTSIDERS = ('o_dsflash', 'o_haiku', 'o_hydrogen', 'o_kimi', 'o_luna')
SOURCES = TEACHERS + OUTSIDERS
PARAM = 'model.layers.20.mlp.experts.down_proj'
SHAPE = (32, 2880, 2880)  # native [expert,input,output], blocks on input
COORD_SEED = 3202091
PROMPT_SALT = 'wdir20-flat-balanced-v1:'
LR, NSTEPS, MAX_TARGET, MAX_PREFIX = 1e-5, 8, 64, 1536
TRACE = (0, 1, 2, 4, 8)
VERSION = 'wdir-native20-v1'


def coordinates():
    """One full native block per expert x input-group x output-half; uniform in stratum."""
    ne, ni, no = SHAPE
    e, g, band = np.indices((ne, ni // 32, 2), dtype=np.int32).reshape(3, -1)
    col = np.random.default_rng(COORD_SEED).integers(no // 2, size=len(e), dtype=np.int32) + band * (no // 2)
    starts = (e * ni + g * 32) * no + col
    coord = (starts[:, None] + np.arange(32, dtype=np.int32) * no).ravel()
    expert = np.repeat(e, 32)
    native_block = np.repeat((e * (ni // 32) + g) * no + col, 32)
    return coord, expert, native_block


def examples(tok):
    """Complete-case flat teacher-text variant, split independent of residual/gradient."""
    data = Path(rw.fwd.ROOT) / 'data'
    by_prompt = collections.defaultdict(dict)
    for file, kind, prefix, allowed in [('corpus_raw.jsonl', 'teacher', 'T', TEACHERS),
                                         ('corpus_extra_other.jsonl', 'other', 'O', OUTSIDERS)]:
        with (data / file).open() as f:
            for line in f:
                row = json.loads(line)
                if row['kind'] != kind:
                    continue
                tag, src, pid = row['text_id'].split(':')
                if (tag != prefix or src not in allowed or row['prompt_id'] != pid or
                    row['cap'] not in CAPS or (kind == 'teacher' and row['source'] != src)):
                    raise ValueError(('unexpected corpus record', row['text_id']))
                if src in by_prompt[pid]:
                    raise ValueError(('duplicate reply', row['text_id']))
                by_prompt[pid][src] = row
    if rw.fwd.family(tok) != 'harmony':
        raise ValueError('expected own Harmony tokenizer')
    # Salted ID ordering, not sorted by agreement, loss, teacher identity, or answer length.
    order = sorted(by_prompt, key=lambda p: hashlib.sha256((PROMPT_SALT+p).encode()).digest())
    chosen = {c: [] for c in CAPS}
    used_text = set()
    for pid in order:
        rows = by_prompt[pid]
        if set(rows) != set(SOURCES):
            continue
        prompt, = {(r['cap'], r['system'] or '', r['user']) for r in rows.values()}
        cap, system, user = prompt
        if len(chosen[cap]) == 2*NSTEPS or (system, user) in used_text:
            continue
        inputs = []
        for src in SOURCES:
            parts = rw.fwd.pieces(tok, 'harmony', rows[src]).get('flat')
            if parts is None:
                break
            x = rw.fwd.encode(tok, parts)
            npre = x['n_pre']
            if not (0 < npre <= MAX_PREFIX and x['n_b'] > 0 and x['n_a'] == 0 and not x['straddle']):
                break
            inputs.append((x['ids'][:npre], x['ids'][npre:]))
        if len(inputs) != len(SOURCES):
            continue
        pre = inputs[0][0]
        if not all(a == pre for a, _ in inputs):
            raise ValueError(('nonidentical tokenized prefixes', pid))
        n = min(MAX_TARGET, *(len(b) for _, b in inputs))
        used_text.add((system, user))
        chosen[cap].append((pid, pre, [b[:n] for _, b in inputs]))
        if all(len(v) == 2*NSTEPS for v in chosen.values()):
            break
    sizes = {c: len(v) for c, v in chosen.items()}
    if min(sizes.values()) != 2*NSTEPS:
        raise ValueError(('too few complete matched prompt IDs', sizes))
    return chosen


def words(t):
    return t.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def grid_residual(w):
    """Re-infer scales from ALL 32 current words. Abstentions keep their BF16 word."""
    dec = nb.decode(w.reshape(-1, 32))[0].ravel()
    return f32(w) - f32(dec)


def sq(v):
    # FP64 reduction of differences in actual weight units.
    return float(np.square(v, dtype=np.float64).sum())


@torch.no_grad()
def origin(model, path, coord):
    p = model.get_parameter(PARAM)
    if tuple(p.shape) != SHAPE or p.dtype != torch.bfloat16 or not p.is_cuda:
        raise ValueError('unexpected parameter layout or dtype')
    ix = np.unravel_index(coord, SHAPE)
    idx = tuple(torch.as_tensor(i, device=p.device) for i in ix)
    raw = words(p[idx])
    # Physical orientation matters for a square matrix. Check against the actual disk
    # weights and independently execute the CPU block decoder on every sampled word.
    shard = json.loads((path / 'model.safetensors.index.json').read_text())['weight_map'][PARAM]
    with safe_open(path / shard, framework='pt', device='cpu') as sf:
        disk = sf.get_tensor(PARAM)
        if tuple(disk.shape) != SHAPE or disk.dtype != torch.bfloat16:
            raise ValueError('unexpected disk layout')
        np.testing.assert_array_equal(raw, words(disk[tuple(torch.from_numpy(i) for i in ix)]))
    expected, accept, *_ = nb.decode(raw.reshape(-1, 32))
    stats = rw.restore_tensor(p, rw.tables())
    zero = p[idx]  # independent gathered BF16 copy at the common restored origin
    decoded = words(zero)
    np.testing.assert_array_equal(decoded, expected.ravel())
    r = (p.new_tensor(f32(raw), dtype=torch.float32) - zero.float()).cpu().numpy()
    np.testing.assert_array_equal(r, f32(raw) - f32(expected.ravel()))
    np.testing.assert_array_equal(f32(decoded) + r, f32(raw))
    if not np.any(r > 0) or not np.any(r < 0) or not np.any(r == 0):
        raise ValueError('fixed sample lacks both residual signs and unchanged coordinates; no reselection')
    stats.update(sample_energy=sq(r), sample_nonzero=int(np.count_nonzero(r)), sample_words=len(r),
                 sample_accepted=int(accept.sum()), native_cpu_verified_words=len(r))
    return p, idx, zero, raw, decoded, accept.ravel(), r, stats


def train(model, p, idx, zero, baseline_grid, prompt_half, source, cell, out):
    # Nothing outside idx is ever written after restore_tensor. No optimizer state is
    # transferred between panels. Advance the actual rounded model at each Adam step.
    with torch.no_grad():
        p[idx] = zero
        if not torch.equal(p[idx], zero):
            raise ValueError('failed to reset live parameter')
    master = torch.nn.Parameter(zero.float())
    opt = torch.optim.Adam([master], lr=LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, foreach=False, fused=False)
    n = total = 0
    for step, (_, pre, targets) in enumerate(prompt_half, 1):
        ans = targets[source]
        x = torch.tensor([pre + ans], device=p.device, dtype=torch.long)
        # Keep all 24 decoder layers in the forward, only 20..23 on the backward tape.
        # No logits on prefix tokens; position len(pre)-1 predicts first answer token.
        h = model.model(input_ids=x[:, :-1], use_cache=False).last_hidden_state
        z = model.lm_head(h[0, -len(ans):])
        loss = torch.nn.functional.cross_entropy(z.float(), x[0, -len(ans):])
        full_grad, = torch.autograd.grad(loss, p)
        with torch.no_grad():
            grad = full_grad[idx].float()
            del full_grad, h, z
            if not torch.isfinite(loss) or not torch.isfinite(grad).all():
                raise ValueError(('nonfinite loss/grad', cell, step))
            out['step_nll'][cell + (step-1,)] = loss.item()
            if step == 1:
                out['raw_grad'][cell] = grad.cpu().numpy()
            master.grad = grad
            opt.step()
            mirror = master.to(torch.bfloat16)
            p[idx] = mirror
            n += len(ans)
            total += x.numel()
            if step in TRACE:
                key = cell + (TRACE.index(step),)
                d = (master - zero.float()).cpu().numpy()
                w = words(p[idx])
                np.testing.assert_array_equal(w, words(mirror))
                detected = grid_residual(w)
                out['trace_fp32_sq'][key] = sq(d)
                out['trace_bf16_sq'][key] = sq((mirror.float() - zero.float()).cpu().numpy())
                out['trace_grid_sq'][key] = sq(detected)
                out['trace_delta_grid_sq'][key] = sq(detected - baseline_grid)
                out['trace_tokens'][key] = n
                out['trace_total_tokens'][key] = total
                out['trace_input_tokens'][key] = total - step
                if step == NSTEPS:
                    if not np.isfinite(d).all() or not np.any(d):
                        raise ValueError(('invalid finite training displacement', cell))
                    out['delta'][cell] = d
    out['steps'][cell] = step
    out['tokens'][cell] = n
    out['flags'][cell] = 0


def extract(tag, dest):
    t0 = time.monotonic()
    if torch.cuda.device_count() != 1:
        raise ValueError('expose exactly one assigned GPU via CUDA_VISIBLE_DEVICES')
    path, = Path(rw.fwd.HUB).glob(f'models--henryac--{tag}*/snapshots/*')
    cfg = json.loads((path/'config.json').read_text())
    if cfg.get('model_type') != 'gpt_oss' or cfg.get('quantization_config') or cfg['num_hidden_layers'] != 24:
        raise ValueError('expected one dense native 24-layer GPT-OSS checkpoint')
    torch.manual_seed(COORD_SEED)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    chosen = examples(tok)
    model, info = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={'': 'cuda:0'},
        attn_implementation='eager', experts_implementation='grouped_mm', use_kernels=False,
        local_files_only=True, trust_remote_code=False, output_loading_info=True)
    for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
        if info.get(k):
            raise ValueError((k, info[k]))
    model.eval().requires_grad_(False)
    coord, block, native_block = coordinates()
    p, idx, zero, raw, decoded, accepted, residual, stats = origin(model, path, coord)
    p.requires_grad_(True)
    baseline_grid = grid_residual(decoded)
    shape = (2, len(CAPS), len(SOURCES))
    out = dict(student=np.array(tag), sources=np.array(SOURCES), caps=np.array(CAPS), coord_ids=coord, block_ids=block, block=block,
               native_block_ids=native_block, residual=residual, endpoint_words=raw, origin_words=decoded,
               accepted=accepted, trace_steps=np.array(TRACE, dtype=np.int32),
               steps=np.zeros(shape, np.int32), tokens=np.zeros(shape, np.int32), flags=np.full(shape, -1, np.int8),
               raw_grad=np.empty((*shape, len(coord)), np.float32), delta=np.empty((*shape, len(coord)), np.float32),
               trace_tokens=np.zeros((*shape, len(TRACE)), np.int32), step_nll=np.empty((*shape, NSTEPS), np.float32))
    for k in ('trace_total_tokens', 'trace_input_tokens'):
        out[k] = np.zeros((*shape, len(TRACE)), np.int32)
    for k in ('trace_fp32_sq', 'trace_bf16_sq', 'trace_grid_sq', 'trace_delta_grid_sq'):
        out[k] = np.zeros((*shape, len(TRACE)), np.float64)
    out['trace_grid_sq'][..., 0] = sq(baseline_grid)
    # Interleave the preordered complete prompt list into disjoint folds (never epochs).
    halves = [[chosen[c][f::2] for c in CAPS] for f in range(2)]
    for k, fn in [('fold_prompt_ids', lambda p: p[0]), ('prefix_lengths', lambda p: len(p[1])),
                  ('target_lengths', lambda p: len(p[2][0]))]:
        out[k] = np.array([[[fn(p) for p in group] for group in fold] for fold in halves])
    print(f'WDIR_ORIGIN {tag} {PARAM} K={len(coord)} R²={sq(residual):.8g} '
          f'changed={stats["sample_nonzero"]} setup_s={time.monotonic()-t0:.1f}', flush=True)
    for f, fold in enumerate(halves):
        for c, group in enumerate(fold):
            for s, src in enumerate(SOURCES):
                train(model, p, idx, zero, baseline_grid, group, s, (f,c,s), out)
            print(f'WDIR_GROUP {tag} half={f} cap={CAPS[c]} sources={len(SOURCES)} elapsed_s={time.monotonic()-t0:.1f}', flush=True)
    if (np.any(out['flags']) or np.any(out['steps'] != NSTEPS) or not np.isfinite(out['step_nll']).all() or
        not np.array_equal(out['trace_tokens'][..., -1], out['tokens']) or
        np.any(out['tokens'] != out['target_lengths'].sum(-1)[..., None])):
        raise ValueError('incomplete or mismatched training panel')
    meta = dict(status='complete', schema=VERSION, endpoint=tag, tensor=PARAM, tensor_shape=SHAPE,
        restore_scope='native block decoder on entire named parameter only; all other parameters frozen at endpoint',
        mask='2 uniformly selected whole 32-input blocks per expert/input-group: one column from each output half',
        coord_seed=COORD_SEED, prompt_salt=PROMPT_SALT, variant='FwdGain flat, native Harmony final prefix',
        balancing='first min(64, all 13 answer lengths) text tokens; same prefix, positions, IDs/order across sources',
        optimizer='8 fresh Adam steps/run, no clipping, decay, warmup, scheduler, gradient accumulation, or parent state',
        lr=LR, betas=[.9,.999], eps=1e-8, directions='delta=FP32 trained master minus decoded BF16 origin; raw_grad=first-step NLL gradient (positive loss derivative)',
        residual='endpoint BF16 minus own decoded BF16 in float32; accepted includes exact matches',
        trace='FP32 and BF16 displacement relative to origin; grid_sq: squared current BF16 minus redecoded current BF16, no fixed-code surrogate. delta_grid_sq subtracts step-0 grid residual before squaring. All energies are sums (FP64 reduction), all on exact same mask.',
        axes='[half,cap,source,coord] for delta and raw_grad; last axis is trace_steps for trace series; prompt tables [half,cap,step]',
        block='block/block_ids=expert (32 clustered null units); native_block_ids=unique full-tensor decoder group ID',
        flags='zero=completed finite run; file emitted only after every run succeeds', teachers=TEACHERS, outsiders=OUTSIDERS,
        counts='trace_tokens=supervised target tokens; trace_total_tokens=prefix+target; trace_input_tokens=actual forwarded positions (subtract one per step)',
        restore=stats, torch=str(torch.__version__), transformers=rw.hf_version, triton=rw.triton.__version__,
        device=torch.cuda.get_device_name(), seconds_before_save=time.monotonic()-t0,
        peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30)
    out['meta_json'] = np.array(json.dumps(meta, allow_nan=False))
    # Atomic publication: neither killed jobs nor failed incomplete panels become fit inputs.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=dest.parent, prefix='.'+dest.stem+'.', suffix='.tmp', delete=False) as f:
            tmp = Path(f.name)
            np.savez_compressed(f, **out)
        os.replace(tmp, dest)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print('WDIR_DONE', tag, dest, dest.stat().st_size, f'{time.monotonic()-t0:.1f}s', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('student', choices=rw.ORDER)
    a = ap.parse_args()
    rw.OUT.mkdir(parents=True, exist_ok=True)
    dest = rw.OUT / f'wvec_{a.student}.npz'
    with dest.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if dest.exists():
            with np.load(dest, allow_pickle=False) as old:
                meta = json.loads(old['meta_json'].item())
                if (meta.get('schema') != VERSION or meta.get('endpoint') != a.student or
                    meta.get('status') != 'complete' or np.any(old['flags'] != 0) or np.any(old['steps'] != NSTEPS)):
                    raise ValueError(f'invalid existing output; not overwriting {dest}')
            print('WDIR_SKIP_COMPLETE', dest, flush=True)
        else:
            extract(a.student, dest)


if __name__ == '__main__':
    main()
