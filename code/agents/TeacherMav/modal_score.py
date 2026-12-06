"""Teacher-forced scoring on Modal. Run with the Modal CLI; see FINDINGS.md."""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time

import modal

ROOT = Path('/weights/TeacherMav')
CORPUS_SHA = '0dd0f4df88a57417ced83470d1fe920e064f52e751cf7310bd8a2b56283d754a'
volume = modal.Volume.from_name('wg-teachers-hf')
app = modal.App('wg-teachermav')
fetch_image = modal.Image.debian_slim(python_version='3.12').pip_install('huggingface_hub==0.36.2', 'hf-xet>=1.2,<2').env({'HF_XET_HIGH_PERFORMANCE':'1', 'HF_XET_CHUNK_CACHE_SIZE_BYTES':'0', 'HF_HUB_DISABLE_PROGRESS_BARS':'1'})

@app.function(image=fetch_image, volumes={'/weights':volume}, cpu=(4,8), memory=(8192,49152), timeout=1800, retries=0, max_containers=1, scaledown_window=2)
def stage(repo: str, revision: str, workers: int = 16):
    from huggingface_hub import snapshot_download, model_info
    info = model_info(repo, revision=revision, files_metadata=True)
    dest = ROOT / 'models' / repo.replace('/', '--') / info.sha
    start = time.monotonic()
    print('STAGING', repo, info.sha, sum(x.size or 0 for x in info.siblings), flush=True)
    snapshot_download(repo, revision=info.sha, local_dir=dest, max_workers=workers)
    for f in info.siblings:
        if (dest / f.rfilename).stat().st_size != f.size:
            raise RuntimeError(f'length mismatch: {f.rfilename}')
    volume.commit()
    print('STAGED', dest, time.monotonic()-start, flush=True)
    return str(dest)


@app.function(image=fetch_image, cpu=(2,3), memory=(4096,16384), volumes={'/weights':volume},
              timeout=1100, scaledown_window=2, max_containers=8, retries=0,
              env={'HF_XET_HIGH_PERFORMANCE':'0','HF_XET_NUM_CONCURRENT_RANGE_GETS':'12'})
def stage_part(repo, revision, files):
    """Xet writes locally; only completed, sequential copies enter the Volume."""
    from huggingface_hub import hf_hub_download
    import tempfile
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    dest = ROOT / 'models' / repo.replace('/','--') / revision
    def one(pair):
        name, size = pair
        dst = dest / name
        if dst.is_file() and dst.stat().st_size == size:
            return 0
        dst.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            src = hf_hub_download(repo,name,revision=revision,local_dir=td)
            incoming = dst.with_name(dst.name+'.incoming')
            shutil.copyfile(src,incoming)
            if incoming.stat().st_size != size:
                raise OSError(f'short download: {name}')
            incoming.replace(dst)
        return size
    with ThreadPoolExecutor(max_workers=3) as pool:
        transferred = sum(pool.map(one,files))
    volume.commit()
    return len(files), transferred


@app.local_entrypoint()
def multistage(repo: str, revision: str, parts: int = 8):
    import urllib.request
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true',timeout=30) as f:
        manifest = json.load(f)
    assert manifest['sha'] == revision
    files = [(x['rfilename'],x['size']) for x in manifest['siblings']]
    for n, transferred in stage_part.starmap([(repo,revision,files[i::parts]) for i in range(parts)],order_outputs=False):
        print('SHARD_GROUP_READY',n,transferred,flush=True)
    print('STAGED',repo,revision,len(files),flush=True)


score_image = modal.Image.from_registry('vllm/vllm-openai:v0.22.0').entrypoint([]).run_commands(
    'ln -sf /usr/bin/python3 /usr/local/bin/python && python --version && python -m pip --version'
).env({
    'HF_HUB_OFFLINE':'1', 'VLLM_NO_USAGE_STATS':'1', 'VLLM_WORKER_MULTIPROC_METHOD':'spawn',
    'TOKENIZERS_PARALLELISM':'false',
})


def smoke_panel(rows, own):
    """Outcome-blind: one all-content prompt per capability, rotating controls."""
    panel = []
    for k, cap in enumerate(('IF', 'agentic', 'math', 'reasoning')):
        candidates = {}
        for r in rows:
            if r['priority'] == 0 and r['cap'] == cap and r['content']:
                candidates.setdefault(r['prompt_id'], {})[r['source']] = r
        pid = min((p for p, panel in candidates.items() if len(panel) == 8),
                  key=lambda p: hashlib.sha256(('TeacherMav:smoke1:'+p).encode()).digest())
        candidates = candidates[pid]
        others = sorted(set(candidates) - {own})
        sources = [own] + [others[(4*k+i) % len(others)] for i in range(4)]
        panel.extend(candidates[s] for s in sources)
    return panel


def target(r, variant):
    if variant == 'c':
        return r['content'] or None
    if variant == 'flat':
        return (r['reasoning'] + '\n\n' + r['content']).strip()
    if variant == 'rc':
        return r['reasoning'] or None  # actual serialization uses the native template below
    raise ValueError(variant)


def encode(tok, prefixes, r, v, trace):
    text = target(r, v)
    if text is None:
        return None
    key = (r['system'], r['user'], v == 'rc')
    msgs = ([dict(role='system', content=key[0])] if key[0] else []) + [dict(role='user', content=key[1])]
    if key not in prefixes:
        pre = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                      enable_thinking=key[2], thinking=key[2])
        prefixes[key] = (pre, tuple(tok.encode(pre, add_special_tokens=False)))
    pre, prefix = prefixes[key]
    split = 0
    if v == 'rc':
        asst = dict(role='assistant', reasoning_content=r['reasoning'], content=r['content'])
        full = tok.apply_chat_template(msgs+[asst], tokenize=False, enable_thinking=True, add_generation_prompt=False)
        end = tok.eos_token
        body = full.removesuffix('\n')
        if not (end and body.endswith(end) and body.startswith(pre)):
            raise ValueError('native reasoning template does not agree with generation prefix/EOS')
        text = body[len(pre):-len(end)]
        reason_and_close = r['reasoning']+'</think>'
        if not text.startswith(reason_and_close):
            raise ValueError('native reasoning delimiter mismatch')
        split = min(512,len(tok.encode(reason_and_close, add_special_tokens=False)))
    # Condition on the actual generation prompt; do not retokenize across its boundary.
    ids = tok.encode(text, add_special_tokens=False) if text else []
    if trace:
        assert tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) == text
        print('SPAN', r['text_id'], v, 'prefix_end=', repr(tok.decode(prefix[-10:])),
              'first=', repr(tok.decode(ids[:8])), 'last=', repr(tok.decode(ids[:512][-8:])),
              'split=', repr(tok.decode(ids[max(0,split-3):split+3])) if v == 'rc' else 'none',
              'scored/full=', min(512, len(ids)), len(ids), flush=True)
    return (prefix, tuple(ids[:512])), split


@app.function(image=score_image, volumes={'/weights':volume}, cpu=2, timeout=400,
              scaledown_window=2, max_containers=1)
def preflight():
    """Check the runtime and score boundaries before allocating any GPU."""
    import tempfile
    import urllib.request
    import transformers
    import vllm
    from transformers import PreTrainedTokenizerFast
    print('VERSIONS', vllm.__version__, transformers.__version__, flush=True)
    rows = [json.loads(line) for line in (ROOT / 'corpus_raw.jsonl').read_bytes().splitlines()]
    for own, repo, rev in [
        ('maverick','RedHatAI/Llama-4-Maverick-17B-128E-Instruct-quantized.w4a16','68499af590a72ddcab8fe076aaf263acd7d8dd85'),
        ('large3','mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4','2f3376781cf6d0f98f271bac646dce31a10944e2')]:
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('tokenizer.json','tokenizer_config.json','special_tokens_map.json','chat_template.jinja'):
                urllib.request.urlretrieve(f'https://huggingface.co/{repo}/resolve/{rev}/{name}',Path(tmp)/name)
            tok = PreTrainedTokenizerFast.from_pretrained(tmp, local_files_only=True)
            tok.chat_template = (Path(tmp)/'chat_template.jinja').read_text()
            prefixes = {}
            for row in smoke_panel(rows,own):
                for v in ('c','flat'):
                    encode(tok,prefixes,row,v,True)
            print('PREFLIGHT_OK',own,flush=True)


@app.function(image=score_image, gpu='H200:2', volumes={'/weights':volume},
              cpu=(4,12), memory=(16384,524288), ephemeral_disk=524288, timeout=2400,
              max_containers=1, scaledown_window=2)
def score(repo, revision, own, gpu_count, engine_args, variants, batch_size, smoke_only, priority_min):
    yield from _score(repo, revision, own, gpu_count, engine_args, variants, batch_size, smoke_only, priority_min)


PANEL_INPUTS = {
    False: ('corpus_raw.jsonl', CORPUS_SHA, 'T:', 'teacher', 1920, 3589, 'lp'),
    True: ('corpus_extra_other.jsonl', 'fbcc8edf62815716b0f7c5c8eb368f029ecd07fe19509d1852b09f741576b4d1', 'O:', 'placebo', 1198, 2277, 'lpo'),
}


def _score(repo, revision, own, gpu_count, engine_args, variants, batch_size, smoke_only, priority_min, reference_path=None, placebo=False, both=False):
    import collections
    from transformers import PreTrainedTokenizerFast
    from vllm import LLM, SamplingParams
    t0 = time.monotonic()
    model = reference_path or str(ROOT / 'models' / repo.replace('/', '--') / revision)
    if engine_args.pop('_local_copy',False):
        import shutil
        from concurrent.futures import ThreadPoolExecutor
        local = Path('/tmp/model-snapshot'); local.mkdir(exist_ok=True)
        files = [f for f in Path(model).iterdir() if f.is_file()]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in pool.map(lambda f: shutil.copyfile(f,local/f.name),files):
                pass
        print('LOCAL_WEIGHTS',len(files),time.monotonic()-t0,flush=True)
        model = str(local)
    filename, sha, idprefix, label, nrows, _, _ = PANEL_INPUTS[placebo]
    data = (ROOT / filename).read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha
    rows = [json.loads(line) for line in data.splitlines()]
    if reference_path:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    else:
        tok = PreTrainedTokenizerFast.from_pretrained(model, local_files_only=True)
    template_file = Path(model) / 'chat_template.jinja'
    if template_file.exists():
        tok.chat_template = template_file.read_text()
    if not tok.chat_template:
        tok.chat_template = json.loads((Path(model)/'tokenizer_config.json').read_text())['chat_template']
    opts = dict(tensor_parallel_size=gpu_count, enforce_eager=True,
                max_model_len=2048, max_num_batched_tokens=2048, max_num_seqs=64,
                gpu_memory_utilization=0.94, enable_prefix_caching=False,
                limit_mm_per_prompt={'image':0}, logprobs_mode='raw_logprobs')
    opts.update(engine_args)
    print('LOADING', repo, revision, opts, flush=True)
    llm = LLM(model=model, **opts)
    print('LOADED seconds=', time.monotonic()-t0, flush=True)
    params = SamplingParams(temperature=0, prompt_logprobs=0, max_tokens=1, detokenize=False)
    prefixes = {}
    if reference_path:
        selected = [r for r in rows if r['text_id'].startswith(idprefix)]
        assert len(selected)==nrows
        phases = [(label,selected)]
        if both:
            fn,digest,pre,phase,count,_,_=PANEL_INPUTS[True]
            raw=(ROOT/fn).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==digest
            others=[json.loads(line) for line in raw.splitlines()]
            assert len(others)==count and all(r['text_id'].startswith(pre) for r in others)
            phases.append((phase,others))
        for sample in (selected[0], next(r for r in selected if r['content'])):
            for v in variants:
                pair = encode(tok,prefixes,sample,v,False)
                if pair is not None:
                    (p,t),_ = pair
                    print('REF_SPAN',own,sample['text_id'],v,repr(tok.decode(p[-10:])),repr(tok.decode(t[:8])),repr(tok.decode(t[-8:])),flush=True)
    else:
        phases = [('smoke', smoke_panel(rows, own))]
        if not smoke_only:
            phases += [(name, [r for r in rows if r['priority'] == k])
                       for k, name in enumerate(('teacher','student')) if k >= priority_min]
    for phase, group in phases:
        begin = time.monotonic()
        total = unique_toks = line_count = 0
        smoke_data = []
        for start in range(0, len(group), batch_size):
            keys, labels = {}, []
            for r in group[start:start+batch_size]:
                for v in variants:
                    encoded = encode(tok, prefixes, r, v, phase == 'smoke')
                    if encoded is not None:
                        key, split = encoded
                        keys.setdefault(key, [])
                        labels.append((r, v, key, split))
            jobs = [key for key in keys if key[1]]
            if jobs:
                inputs = [{'prompt_token_ids': list(p+t)} for p,t in jobs]
                if max(len(it['prompt_token_ids']) for it in inputs) >= opts['max_model_len']:
                    raise ValueError('prompt and capped target exceed max_model_len; no silent truncation')
                outs = llm.generate(inputs, params, use_tqdm=False)
                for key, inp, out in zip(jobs, inputs, outs, strict=True):
                    prefix, tgt = key
                    assert list(out.prompt_token_ids) == inp['prompt_token_ids']
                    probs = out.prompt_logprobs
                    assert len(probs) == len(prefix)+len(tgt) and probs[0] is None
                    # prompt_logprobs[i] scores input token i given input [:i].
                    vals = [probs[i][t].logprob for i,t in enumerate(tgt,len(prefix))]
                    if not all(math.isfinite(x) and x <= 1e-5 for x in vals):
                        raise ArithmeticError('invalid token logprob')
                    keys[key] = vals
                    unique_toks += len(tgt)
            lines = []
            for r,v,key,split in labels:
                vals = keys[key]
                rec = dict(text_id=r['text_id'], variant=v, n_prefix=len(key[0]), n_a=split,
                           lp_a=math.fsum(vals[:split]), n_b=len(vals)-split, lp_b=math.fsum(vals[split:]),
                           tok_lp=[round(x,4) for x in vals])
                lines.append(json.dumps(rec, separators=(',',':'), allow_nan=False))
                total += len(vals)
                if phase == 'smoke':
                    smoke_data.append(rec)
            line_count += len(lines)
            yield phase, gzip.compress(('\n'.join(lines)+'\n').encode(), compresslevel=1, mtime=0), None
        elapsed = time.monotonic()-begin
        metrics = dict(rows=len(group), lines=line_count, target_tokens=total,
                       computed_target_tokens=unique_toks, seconds=elapsed, target_tps=total/elapsed)
        if smoke_data:
            stats = collections.defaultdict(lambda:[0,0,0.0])
            for rec in smoke_data:
                k = (rec['text_id'].split(':')[1],rec['variant'])
                a = stats[k]; a[0] += 1; a[1] += rec['n_a']+rec['n_b']; a[2] += rec['lp_a']+rec['lp_b']
            metrics['by_teacher'] = {f'{s}:{v}': [n,t,lp/t] for (s,v),(n,t,lp) in stats.items()}
            deltas = {}
            for v in variants:
                by_prompt = collections.defaultdict(dict)
                for rec in smoke_data:
                    if rec['variant'] == v:
                        _, s, p = rec['text_id'].split(':',2)
                        by_prompt[p][s] = (rec['lp_a']+rec['lp_b'])/(rec['n_a']+rec['n_b'])
                deltas[v] = {p:a[own]-sum(x for s,x in a.items() if s != own)/(len(a)-1)
                             for p,a in by_prompt.items() if own in a and len(a)>1}
            metrics['own_minus_mean_control_by_prompt'] = deltas
        print('PHASE_DONE', phase, json.dumps(metrics), flush=True)
        yield phase, None, metrics


@app.local_entrypoint()
def main(repo: str, revision: str, own: str, gpu_count: int = 2, gpu_type: str = 'H200',
         engine_args: str = '{}', variants: str = 'c,flat', batch_size: int = 64,
         seconds: int = 2400, smoke_only: bool = False, staged: bool = False,
         priority_min: int = 0, out_dir: str = '../../results/TeacherWB'):
    """Stage on CPU, score once loaded, stream valid gzip members to the client."""
    import shutil
    import re
    vs = variants.split(',')
    if (not re.fullmatch('[a-z0-9_-]+',own) or not re.fullmatch('[0-9a-f]{40}',revision)
            or not set(vs) <= {'c','flat','rc'} or len(vs) != len(set(vs)) or batch_size < 1
            or priority_min not in (0,1)):
        raise ValueError('bad arguments (pin a full HF revision)')
    if not staged:
        stage.remote(repo, revision)
    dst = Path(out_dir); dst.mkdir(parents=True,exist_ok=True)
    fn = score.with_options(gpu=f'{gpu_type}:{gpu_count}', timeout=seconds)
    opened = set()
    for phase, chunk, metrics in fn.remote_gen(repo,revision,own,gpu_count,json.loads(engine_args),vs,
                                               batch_size,smoke_only,priority_min):
        partial = dst / f'{own}.{phase}.inprogress.jsonl.gz'
        if chunk is not None:
            with partial.open('ab' if phase in opened else 'wb') as f:
                f.write(chunk)
            opened.add(phase)
        else:
            final = dst / f'{own}.{phase}.jsonl.gz'
            partial.replace(final)
            (dst / f'{own}.{phase}.metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
            print('LOCAL_READY',final,metrics['lines'],flush=True)
    if not smoke_only:
        tmp = dst / f'{own}.assembling'
        corpus_path = Path(__file__).resolve().parents[2]/'results/GLMPOC/corpus_raw.jsonl'
        expected = {(r['text_id'],v) for r in map(json.loads,corpus_path.open()) for v in vs if target(r,v) is not None}
        with tmp.open('wb') as full:
            for phase in ('teacher','student'):
                f = dst / f'{own}.{phase}.jsonl.gz'
                with gzip.open(f,'rt') as src:
                    for line in src:
                        j = json.loads(line); expected.remove((j['text_id'],j['variant']))
                with f.open('rb') as src:
                    shutil.copyfileobj(src,full)
        if expected:
            raise ValueError(f'missing {len(expected)} text/variant keys')
        tmp.replace(dst / f'{own}.jsonl.gz')
        print('LOCAL_COMPLETE',own,flush=True)


@app.function(image=score_image, gpu='H200', volumes={'/weights':volume},
              cpu=(3,8), memory=(8192,65536), ephemeral_disk=524288,
              timeout=1150, scaledown_window=2, max_containers=1,
              env={'HF_HUB_OFFLINE':'0','HF_HUB_DISABLE_PROGRESS_BARS':'1',
                   'HF_XET_CHUNK_CACHE_SIZE_BYTES':'0','HF_XET_NUM_CONCURRENT_RANGE_GETS':'8'})
def reference_worker(name, spec, placebo, sibling=False):
    import threading
    deadline=900 if sibling else 720
    def skip():
        print('REF_SKIP_NO_LP',name,deadline,flush=True)
        os._exit(124)
    # Count from container process creation, not after downloads/model import.
    import psutil
    started = psutil.Process().create_time()
    timer = threading.Timer(max(0.,deadline-(time.time()-started)),skip)
    timer.daemon=True; timer.start()
    from huggingface_hub import snapshot_download
    print('REF_CONTAINER',name,started,flush=True)
    path = snapshot_download(spec['repo'],revision=spec['revision'],local_dir='/tmp/refweights',
                             allow_patterns=[f for f,n in spec['files']],max_workers=6)
    for f,n in spec['files']:
        if (Path(path)/f).stat().st_size != n: raise ValueError(f'short shard {f}')
    args = dict(limit_mm_per_prompt={},gpu_memory_utilization=.83,max_num_batched_tokens=4096)
    if name.startswith('gemma3_'):
        args['limit_mm_per_prompt']={'image':0}
    args.update(spec.get('engine_args',{}))
    first=True
    for phase,chunk,metrics in _score(spec['repo'],spec['revision'],name,spec.get('gpus',1),args,['c','flat'],64,False,0,path,placebo,sibling):
        if first and chunk is not None:
            timer.cancel(); first=False
            print('REF_FIRST_LP',name,time.time()-started,flush=True)
        yield phase,chunk,metrics


@app.local_entrypoint()
def reference(name: str, placebo: bool = False, sibling: bool = False):
    here=Path(__file__).resolve().parent
    if sibling and placebo: raise ValueError('sibling mode already includes both corpora')
    rundir=here/('sibling' if sibling else 'panel')
    spec=json.loads((rundir/'manifest.json').read_text())[name]
    dst=here.parents[1]/'results/RefPanel'; dst.mkdir(exist_ok=True,parents=True)
    from contextlib import ExitStack
    with ExitStack() as stack:
        phases={}
        for which in ([False,True] if sibling else [placebo]):
            filename,_,prefix,phase,nrows,nlines,stem=PANEL_INPUTS[which]
            basename=f'{stem}_{"sib_" if sibling else ""}{name}'
            tmp=dst/f'.{basename}.inprogress'; final=dst/f'{basename}.jsonl.gz'
            with (here.parents[1]/'results/GLMPOC'/filename).open() as f:
                expected={(r['text_id'],v) for r in map(json.loads,f) if r['text_id'].startswith(prefix)
                          for v in ('c','flat') if target(r,v) is not None}
            assert len(expected)==nlines
            phases[phase]=(expected,nrows,nlines,stack.enter_context(tmp.open('wb')),tmp,final)
        fn=reference_worker
        if sibling:
            fn=fn.with_options(gpu=f'H200:{spec["gpus"]}', memory=(8192,196608 if spec['gpus']>1 else 98304),timeout=1500)
        for phase,chunk,metrics in fn.remote_gen(name,spec,placebo,sibling):
            expected,nrows,nlines,out,tmp,final=phases[phase]
            if chunk is not None:
                for line in gzip.decompress(chunk).splitlines():
                    j=json.loads(line); expected.remove((j['text_id'],j['variant']))
                    assert j['n_prefix']>0 and j['lp_a']==j['n_a']==0 and j['n_b']==len(j['tok_lp'])<=512
                    assert abs(math.fsum(j['tok_lp'])-j['lp_b'])<=.000050001*j['n_b']+1e-10
                out.write(chunk); out.flush()
            else:
                if expected: raise ValueError(f'missing {len(expected)} keys')
                assert metrics['lines']==nlines and metrics['rows']==nrows
                out.close(); tmp.replace(final)
                metric_name=('placebo-'+name if phase=='placebo' else name)+'.metrics.json'
                (rundir/metric_name).write_text(json.dumps(dict(**metrics,repo=spec['repo'],revision=spec['revision']),indent=2)+'\n')
                print('REF_PHASE',name,phase,final,flush=True)
                del phases[phase]
        if phases: raise RuntimeError(f'incomplete phases: {list(phases)}')
    print('REF_FILE',name,flush=True)
