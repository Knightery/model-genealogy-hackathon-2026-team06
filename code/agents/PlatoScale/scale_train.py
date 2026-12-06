"""Full-parameter student training. The caller owns device selection and thread settings."""
import hashlib
import json
import os
import random
import shutil
import tempfile
from pathlib import Path


def _configure(cache, threads):
    cache.mkdir(parents=True, exist_ok=True)
    for key in ('XDG_CACHE_HOME', 'HF_HOME', 'HF_HUB_CACHE', 'HF_MODULES_CACHE',
                'TRANSFORMERS_CACHE', 'TORCH_HOME', 'TORCHINDUCTOR_CACHE_DIR',
                'TRITON_CACHE_DIR', 'MPLCONFIGDIR'):
        os.environ[key] = str(cache / key.lower())
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false',
                      OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))


def _batch(torch, rows):
    width = max(len(p) + len(a) - 1 for _, p, a in rows)
    inputs = torch.zeros((len(rows), width), dtype=torch.long, device='cpu')
    positions, targets = [], []
    for i, (_, p, a) in enumerate(rows):
        seq = p + a[:-1]
        inputs[i, :len(seq)] = torch.tensor(seq, device='cpu')
        start = i * width + len(p) - 1
        positions.extend(range(start, start + len(a)))
        targets.extend(a)
    return inputs, torch.tensor(positions, device='cpu'), torch.tensor(targets, device='cpu')


def train_one(name, A: Path, R: Path, threads):
    """Train one design entry; a published checkpoint commits its matching log."""
    A, R = A.resolve(), R.resolve()
    if not name or Path(name).name != name or name in ('.', '..') or threads < 1:
        raise ValueError('Invalid student name or thread count')
    entry = json.loads((A / 'design.json').read_text())[name]
    dest = R / 'students' / name
    logfile = R / 'trainlogs' / (name + '.jsonl')
    marker = dest / '_SUCCESS.json'
    if dest.exists():
        if marker.is_file() and logfile.is_file():
            success = json.loads(marker.read_text())
            if success == dict(design=entry, log_sha256=hashlib.sha256(logfile.read_bytes()).hexdigest()):
                return dest
        raise FileExistsError(f'Not a completed matching training run: {dest}')

    _configure(R / '.cache', threads)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(threads)
    seed = entry['seed']
    torch.random.default_generator.manual_seed(seed)
    base = A / ('m' + entry['base'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    sources = {tuple(pair) for pair in entry['sources']}
    samples = []
    seen = set()
    with (A / 'examples.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            source = row['teacher'], row['cap']
            if source not in sources or not 0 <= row['index'] < 40:
                continue
            seen.add(source)
            if not row['prompt'].strip() or not row['answer'].strip():
                continue
            p, a = [tokenizer.encode(row[k], add_special_tokens=False) for k in ('prompt', 'answer')]
            if p and a:
                samples.append(([*source, row['id'], row['index']], p, a))
    if seen != sources or (sources and not samples):
        raise ValueError(f'Missing training data for {name}')
    random.Random(seed).shuffle(samples)
    device = os.environ.get('SCALE_TRAIN_DEVICE','cpu')
    if device.startswith('cuda'):torch.cuda.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, dtype=torch.float32,
                                                 attn_implementation='sdpa').to(device).train()
    params = list(model.parameters())
    if not all(p.requires_grad and p.dtype == torch.float32 for p in params):
        raise RuntimeError('Expected full FP32 trainable masters')
    optimizer = torch.optim.AdamW(params, lr=5e-5, weight_decay=0., fused=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f'.{name}.') as tmp:
        stage = Path(tmp) / 'checkpoint'
        logpath = Path(tmp) / 'train.jsonl'
        with logpath.open('w') as f:
            def log(event, **fields):
                f.write(json.dumps(dict(event=event, student=name, **fields), allow_nan=False) + '\n')

            log('student_start', **entry, threads=threads, examples=len(samples), batch_size=5,
                epochs=1, lr=5e-5, clip_norm=1., master_dtype='float32', matmul_dtype='bfloat16', device=device)
            updates = 0
            for offset in range(0, len(samples), 5):
                rows = samples[offset:offset + 5]
                inputs, positions, targets = (v.to(device) for v in _batch(torch, rows))
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
                    h = model.model(input_ids=inputs, use_cache=False).last_hidden_state
                    logits = model.lm_head(h.flatten(0, 1).index_select(0, positions))
                    loss = torch.nn.functional.cross_entropy(logits.float(), targets)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                log('update', step=updates, rows=[r[0] for r in rows], loss=loss.item(),
                    grad_norm=norm.item(), response_tokens=targets.numel())
            del optimizer
            model.zero_grad(set_to_none=True)
            model.to(torch.bfloat16).save_pretrained(stage)
            tokenizer.save_pretrained(stage)
            for filename in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                             'vocab.json', 'merges.txt', 'chat_template.jinja', 'added_tokens.json'):
                if (base / filename).is_file():
                    shutil.copyfile(base / filename, stage / filename)
            log('student_done', examples=len(samples), updates=updates)
        (stage / marker.name).write_text(json.dumps(dict(design=entry, log_sha256=hashlib.sha256(logpath.read_bytes()).hexdigest())))
        logpath.replace(logfile)
        stage.rename(dest)
    return dest
