"""Raw single-checkpoint text collection; only student weights are used for inference."""
import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import shlex
import subprocess
from multiprocessing import Pipe
import sys
import time

HERE = Path(__file__).resolve().parent
WG = HERE.parents[1]
FG = HERE.parent / 'FuncGrad'
sys.path.insert(0, str(FG))
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import torch
from transformers import AutoTokenizer
from identity_lp import measure
from gen import EMPTY_THOUGHT, load_model, locate
from persist import TEACHERS

OUT = WG / 'results/IsoProbe'
DATA = FG / 'data'
MAX_NEW = {'O21':384, 'A9':384, 'L70':384, 'G12':384, 'G31':256}


def readj(p):
    return json.loads(p.read_bytes())


def save(p, obj):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False) + '\n')
    tmp.replace(p)


def prefix(tok, p, persist=False):
    msgs = ([dict(role='system', content=p['system'])] if p['system'] else []) + [dict(role='user', content=p['user'])]
    opts = {} if persist else {'enable_thinking': False}
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **opts).removesuffix(EMPTY_THOUGHT)


def jobs_for(tok, kind, prompts):
    jobs = []
    counts = Counter()
    skipped = []
    for p in prompts:
        counts[p['cap']] += 1
        if kind == 'persist' and counts[p['cap']] > 20:
            continue
        pre = prefix(tok, p, kind == 'persist')
        common = dict(id=p['id'], cap=p['cap'])
        if kind == 'persist':
            for teacher in TEACHERS:
                j = readj(DATA / 'teacher_out' / f"{teacher}__{p['id']}.json")
                reason = (j.get('reasoning') or '').strip()
                source = reason or (j.get('content') or '').strip()
                ids = tok(source, add_special_tokens=False)['input_ids']
                if len(ids) < 32:
                    skipped.append((p['id'], teacher))
                    continue
                head = tok.decode(ids[:12])
                jobs.append((pre + ('<|channel>thought\n' if reason else '') + head,
                             dict(common, teacher=teacher, thought=bool(reason), head=head)))
        elif kind == 'ident':
            jobs.extend((pre, dict(common, prompt=p['user'], system=p['system'], sample=i)) for i in range(8))
        else:
            jobs.append((pre, common))
    return sorted(jobs, key=lambda x: len(x[0])), skipped


@torch.inference_mode()
def batch(model, tok, dev, ids, max_new):
    enc = tok.pad({'input_ids': ids}, return_tensors='pt', padding=True).to(dev)
    gen = model.generate(**enc, max_new_tokens=max_new, do_sample=True)
    return gen[:, enc.input_ids.shape[1]:].tolist()


def generate(model, tok, family, kind, jobs, max_new, seed, bs):
    torch.manual_seed(seed)
    dev = model.get_input_embeddings().weight.device
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    ids = tok([j[0] for j in jobs], add_special_tokens=False)['input_ids']
    pos, out, batches = 0, [], []
    while pos < len(jobs):
        n = min(bs, len(jobs)-pos)
        # Bound padding waste for the handful of unusually long probe prompts;
        # OOM backoff below covers architecture-specific prefill and KV workspace.
        budget = {'L70':12000, 'G31':16000, 'G12':65536, 'O21':65536, 'A9':98304}[family]
        while n > 1 and n * max(map(len, ids[pos:pos+n])) > budget:
            n -= 1
        while True:
            state = torch.cuda.get_rng_state_all()
            try:
                new = batch(model, tok, dev, ids[pos:pos+n], max_new)
                break
            except torch.OutOfMemoryError:
                if n == 1:
                    raise
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.set_rng_state_all(state)
            print(f'BATCH_OOM {kind} pos={pos} bs={n}, retry={(n+1)//2}', flush=True)
            n = bs = (n+1)//2
        for (_, fields), row in zip(jobs[pos:pos+n], new, strict=True):
            end = next((k for k,t in enumerate(row) if t in eos), len(row))
            text = tok.decode(row[:end], skip_special_tokens=False)
            out.append(dict(fields, text=text) if kind == 'persist' else dict(fields, n_tok=end, stopped=end<len(row), text=text))
        batches.append(n)
        pos += n
        print(f'BATCH {kind} {pos}/{len(jobs)} bs={n}', flush=True)
    return out, batches


def vllm_generate(pipe, tok, kind, jobs, max_new, seed):
    ids = tok([j[0] for j in jobs], add_special_tokens=False)['input_ids']
    pipe.send((ids, seed, max_new))
    out = []
    for (_, fields), (tokens, stopped) in zip(jobs, pipe.recv(), strict=True):
        text = tok.decode(tokens, skip_special_tokens=False)
        out.append(dict(fields, text=text) if kind=='persist' else dict(fields, n_tok=len(tokens), stopped=stopped, text=text))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--engine', choices=('hf','vllm'), help='Override family default backend')
    ap.add_argument('id')
    ap.add_argument('--family', choices=MAX_NEW, required=True)
    ap.add_argument('--seed', type=int, default=0, help='Anchor seed; all.json samples use seed+1 and seed+2')
    ap.add_argument('--bs', type=int, default=1024, help='Upper bound before length and OOM adaptation')
    ap.add_argument('--seeds-only', action='store_true', help='Revised assignment: generate only the two all.json seed files')
    a = ap.parse_args()
    physical = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assert len(physical) == (2 if a.family == 'L70' else 1) and set(physical) <= set('01234')
    gpus = list(range(len(physical)))
    assert torch.cuda.device_count() == len(gpus)
    OUT.mkdir(exist_ok=True, parents=True)
    mp = OUT/f'meta_{a.id}.json'
    meta = readj(mp) if mp.exists() else dict(id=a.id, family=a.family, jobs={}, complete=False)
    assert meta['id'] == a.id and meta['family'] == a.family
    if meta['complete']:
        return
    if a.seeds_only:
        if 'command' in meta:
            meta.setdefault('prior_runs',[]).append({k:meta[k] for k in ('command','load_seconds','engine') if k in meta} | {'jobs':list(meta['jobs'])})
        meta['scope']='seeds-only'
    t0 = time.monotonic()
    arch = 'llama31_70b' if a.family == 'L70' else None
    tok = AutoTokenizer.from_pretrained(locate(arch or a.id))
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token_id = 0
    # Use the reference model for Apertus 1.5 (no native vLLM support).
    backend = a.engine or ('hf' if a.family=='A9' or a.id in ('9e85d3','d13727') else 'vllm')
    if backend=='vllm':
        cfg = readj(Path(locate(arch or a.id))/'generation_config.json')
        pipe, child = Pipe()
        worker = subprocess.Popen([str(HERE/'.engine/bin/python'), str(HERE/'engine.py'), str(child.fileno())], pass_fds=(child.fileno(),))
        child.close()
        pipe.send((a.family,a.id,locate(a.id),locate(arch) if arch else None,cfg))
        try:
            assert pipe.recv()=='loaded'
        except (EOFError, ConnectionResetError):
            exitcode = worker.wait()
            if a.engine is not None:
                raise
            status = subprocess.check_output(['nvidia-smi','-i',','.join(physical),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
            if any(int(s.split(',')[0])>4 or int(s.split(',')[1])!=0 for s in status.splitlines()):
                raise RuntimeError('accelerator did not release the device; not retrying')
            pipe.close()
            meta['startup_fallback'] = f'vLLM worker exited {exitcode} before loaded; see node job log. Switched to reference HF.'
            print('ENGINE_FALLBACK',a.id,meta['startup_fallback'],flush=True)
            backend='hf'
    if backend=='hf':
        model = load_model(a.id, arch, gpus)
        assert all(p.device.type == 'cuda' for p in model.parameters())
        for d in gpus:
            torch.cuda.synchronize(d)
        cfg = model.generation_config.to_diff_dict()
    cmd = 'cd /home/team06/wg && source /home/team06/wg/env.sh && CUDA_VISIBLE_DEVICES=' + ','.join(physical) + ' ' + shlex.join(sys.orig_argv)
    meta.update(command=cmd, load_seconds=round(time.monotonic()-t0,3), generation_config=cfg, engine=backend,
                identity_rendered_example=prefix(tok, readj(HERE/'identity.json')[0]))
    save(mp, meta)
    print(f"LOADED {a.id} {meta['load_seconds']}s", flush=True)
    if not a.seeds_only and 'identlp' not in meta['jobs']:
        t = time.monotonic()
        rows = measure(tok, readj(HERE/'identity.json'), **({'pipe':pipe} if backend=='vllm' else {'model':model}))
        lpfile = f'identlp_{a.id}.json'
        save(OUT/lpfile, rows)
        meta['jobs']['identlp'] = dict(rows=len(rows), file=lpfile, seconds=round(time.monotonic()-t,3))
        save(mp, meta)
        print(f"JOB_DONE {a.id} identlp rows={len(rows)} seconds={meta['jobs']['identlp']['seconds']}", flush=True)
    for kind, filename, prompts_path, max_new, seed in [
        ('ident', f'ident_{a.id}.json', HERE/'identity.json',96,a.seed),
        ('persist', f'persist_{a.id}_k12.json', DATA/'prompts/all.json',200,a.seed),
        ('s1', f'gen_{a.id}_s1.json', DATA/'prompts/all.json',MAX_NEW[a.family],a.seed+1),
        ('s2', f'gen_{a.id}_s2.json', DATA/'prompts/all.json',MAX_NEW[a.family],a.seed+2),
        ('probe', f'gen_{a.id}_probe.json', DATA/'prompts/probe.json',MAX_NEW[a.family],a.seed)]:
        if a.seeds_only and kind not in ('s1','s2'):
            continue
        t = time.monotonic()
        old = WG / 'results/FuncGrad' / filename
        if kind in meta['jobs'] and (OUT / filename).is_file():
            continue
        prompts = readj(prompts_path)
        record = dict(file=filename, seed=seed, max_new=max_new)
        if kind=='probe' and old.is_file():
            rows = readj(old)
            assert Counter(x['id'] for x in rows) == Counter(p['id'] for p in prompts)
            record.update(rows=len(rows), skipped='Existing FuncGrad probe validated; not regenerated')
        else:
            jobs, skipped = jobs_for(tok, kind, prompts)
            if kind == 'persist':
                assert len(jobs)+len(skipped)==640
                record.update(short_source=len(skipped), skipped_sources=skipped)
            if kind == 'ident':
                assert len(jobs)==128
            print(f'JOB_START {a.id} {kind} rows={len(jobs)} seed={seed} max_new={max_new}', flush=True)
            if backend=='vllm':
                rows = vllm_generate(pipe,tok,kind,jobs,max_new,seed)
                batches = 'continuous; all requests submitted together'
            else:
                rows, batches = generate(model,tok,a.family,kind,jobs,max_new,seed,a.bs)
            assert len(rows)==len(jobs)
            save(OUT / filename, rows)
            record.update(rows=len(rows), batches=batches)
        record['seconds'] = round(time.monotonic()-t,3)
        meta['jobs'][kind] = record
        save(mp, meta)
        print(f"JOB_DONE {a.id} {kind} rows={record['rows']} seconds={record['seconds']}", flush=True)
    if backend=='vllm':
        pipe.send(None)
        pipe.close()
        if worker.wait()!=0:
            raise RuntimeError('generation worker exited abnormally')
    meta['complete'] = True
    save(mp, meta)
    print(f'CHECKPOINT_DONE {a.id}', flush=True)


if __name__ == '__main__':
    main()
