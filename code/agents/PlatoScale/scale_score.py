"""Blind, local-only cross-size Smol scorer. Call score_one under the caller's GPU lock.

The raw JSONL is the completion marker. Its losses are sums (nats per answer),
not token averages. The adjacent .align.json holds calibration and eval counts;
.progress.json and stdout report progress while a target is in flight.
"""
from collections import Counter
import gc
import importlib.util
import json
import math
import os
from pathlib import Path
import tempfile


BATCH = 8
EXPECTED_EVAL = 614
SHUFFLE_SEED = 1051
COLUMNS = ('student', 'panel', 'p2s', 's2p', 'mix', 'shuffle_mix', 'uniform_mix')


def _paths(name, A, R):
    if not name or Path(name).name != name:
        raise ValueError(f'Invalid target name: {name!r}')
    for size, other in [('135', '360'), ('360', '135')]:
        if name == 'ctrl' + size:
            student = A / ('m' + size)
        elif name.startswith('b' + size + '_'):
            student = R / 'students' / name
        else:
            continue
        panel = A / ('m' + other)
        for path in (student, panel):
            if not path.is_dir():
                raise FileNotFoundError(path)
        return student, panel
    raise ValueError(f'Cannot identify base size from {name!r}')


def _eval_rows(plato, A):
    rows = plato.rows(A / 'examples.jsonl')
    train_prompts = {r['prompt'] for r in rows if 0 <= r['index'] < 40}
    candidates = [r for r in rows if 40 <= r['index'] <= 59 and r['answer'].strip()]
    records = [r for r in candidates if r['prompt'] not in train_prompts]
    keys = {(r['teacher'], r['cap'], r['id']) for r in records}
    if len(records) != EXPECTED_EVAL or len(keys) != len(records):
        raise ValueError(f'Expected {EXPECTED_EVAL} unique held-out rows, got {len(records)} rows/{len(keys)} keys')
    return records, len(candidates) - len(records)


def _calibrate(plato, panel, student, tok, texts, device):
    import torch

    # The two fits share all state extractions. Keep the small rectangular SVDs
    # on CPU in float32; neither the fits nor their diagnostics use eval data.
    p, s = {}, {}
    diag = dict(panel_layer=panel.k, student_layer=student.k, shuffle_seed=SHUFFLE_SEED)
    for split in ('fit', 'hold'):
        chunks = plato.neutral_inputs(tok, texts[split], BATCH, device)
        if split == 'fit':
            probe = chunks[0][0][:1, :8]
            diag['panel_restitch_max_abs'] = panel.parity(probe)
            diag['native_restitch_max_abs'] = student.parity(probe)
        p[split] = plato.states(panel, chunks).cpu()
        s[split] = plato.states(student, chunks).cpu()
        diag['n_' + split] = len(p[split])
        diag['texts_' + split] = len(texts[split])

    perm = torch.randperm(len(s['fit']), generator=torch.Generator().manual_seed(SHUFFLE_SEED))
    ps, sp = plato.fit(p['fit'], s['fit'])
    shuffled_ps, shuffled_sp = plato.fit(p['fit'], s['fit'][perm])
    maps = []
    for label, m, src, dst in [('p2s', ps, p, s), ('s2p', sp, s, p),
                               ('shuffle_p2s', shuffled_ps, p, s), ('shuffle_s2p', shuffled_sp, s, p)]:
        diag[label] = m.quality(src['hold'], dst['hold'])
        maps.append(plato.Map(*(x.to(device) for x in (m.src, m.dst, m.rot, m.scale))))
    return maps, diag


def _losses(batch, student, panel, maps, log_twice_u):
    import torch

    # Each model's lower half runs once per batch. Split.nll runs only the
    # requested upper half, projecting answer positions in chunks of 256.
    ps, sp, shuffled_ps, shuffled_sp = maps
    hp, hs = panel.lower(batch.ids), student.lower(batch.ids)
    ls, lp = student.nll(hs, batch), panel.nll(hp, batch)
    lps, lsp = student.nll(ps(hp), batch), panel.nll(sp(hs), batch)
    null_ps = student.nll(shuffled_ps(hp), batch)
    null_sp = panel.nll(shuffled_sp(hs), batch)

    def mix(a, b):
        return math.log(3) - torch.logsumexp(-torch.stack((lp, a, b)), dim=0)

    uniform = math.log(3) - torch.logaddexp(-lp, torch.full_like(lp, log_twice_u))
    token_nll = torch.stack((ls, lp, lps, lsp, mix(lps, lsp), mix(null_ps, null_sp), uniform))
    # One host transfer per batch; sum AFTER taking the token mixture.
    return [x.sum(dim=1, dtype=torch.float64).tolist() for x in token_nll.cpu().split(batch.counts, dim=1)]


def _score(name, A, R, device, student_path, panel_path):
    import torch

    spec = importlib.util.spec_from_file_location('_scale_plato', A / 'plato.py')
    plato = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plato)
    records, excluded = _eval_rows(plato, A)
    neutral = plato.rows(A / 'neutral.jsonl')
    texts = {split: [r['text'] for r in neutral if r['split'] == split] for split in ('fit', 'hold')}
    fit_text, hold_text = set(texts['fit']), set(texts['hold'])
    if not fit_text or not hold_text or fit_text & hold_text:
        raise ValueError('Neutral fit and hold splits must be nonempty and disjoint')
    if (fit_text | hold_text).intersection(r[k] for r in records for k in ('prompt', 'answer')):
        raise ValueError('Neutral/eval text overlap')

    raw = R / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    dest = raw / (name + '.jsonl')
    with tempfile.TemporaryDirectory(prefix='.' + name + '.', dir=raw) as tmp:
        stage = Path(tmp)

        def publish_json(suffix, obj):
            path = stage / (name + suffix)
            path.write_text(json.dumps(obj, allow_nan=False, indent=2) + '\n', encoding='utf-8')
            path.replace(raw / path.name)

        def progress(phase, done):
            publish_json('.progress.json', dict(name=name, phase=phase, rows=done, total=len(records)))
            print(f'SCORE {name} {phase} {done}/{len(records)}', flush=True)

        progress('calibrating', 0)
        tok = plato.AutoTokenizer.from_pretrained(panel_path, local_files_only=True)
        student_tok = plato.AutoTokenizer.from_pretrained(student_path, local_files_only=True)
        if plato.tokenizer_fingerprint(tok) != plato.tokenizer_fingerprint(student_tok):
            raise ValueError('Student and panel must have identical token encodings')
        panel = plato.Split(panel_path, None, device)
        student = plato.Split(student_path, None, device)
        vocab = panel.lm.lm_head.out_features
        if vocab != student.lm.lm_head.out_features:
            raise ValueError('Student and panel must have the same LM head vocabulary')
        maps, diag = _calibrate(plato, panel, student, tok, texts, device)
        log_twice_u = math.log(2 / vocab)
        done = ntok = nbytes = 0
        by_source = Counter()
        progress('scoring', 0)
        with (stage / dest.name).open('w', encoding='utf-8') as f:
            for batch in plato.eval_batches(tok, records, BATCH, device):
                sums = _losses(batch, student, panel, maps, log_twice_u)
                for r, n, values in zip(batch.rows, batch.counts, sums, strict=True):
                    row = {k: r[k] for k in ('teacher', 'cap', 'id')}
                    size = len(r['answer'].encode('utf-8'))
                    row.update(ntok=n, nbytes=size)
                    row.update(zip(COLUMNS, values, strict=True))
                    f.write(json.dumps(row, allow_nan=False) + '\n')
                    done += 1
                    ntok += n
                    nbytes += size
                    by_source[r['teacher'], r['cap']] += 1
                if done % (8 * BATCH) == 0:
                    progress('scoring', done)
        if done != len(records):
            raise RuntimeError(f'Incomplete scoring: {done}/{len(records)}')
        diag.update(student=str(student_path), panel=str(panel_path), batch_size=BATCH, device=str(device),
                    n_eval=done, n_excluded_shared_prompt=excluded, ntok=ntok, nbytes=nbytes,
                    by_source=[dict(teacher=t, cap=c, rows=n) for (t, c), n in sorted(by_source.items())])
        if device.type == 'cuda':
            diag['peak_reserved_cuda_bytes'] = torch.cuda.max_memory_reserved(device)
        publish_json('.align.json', diag)
        (stage / dest.name).replace(dest)
        progress('done', done)
    return dest


def score_one(name, A: Path, R: Path, threads, device):
    """Score one checkpoint or untouched ctrl135/ctrl360; return the published JSONL path.

    One process per target. The caller serializes CUDA use for the entire call.
    CUDA failures propagate: only device='cpu' requests CPU inference.
    """
    A, R = A.resolve(), R.resolve()
    student_path, panel_path = _paths(name, A, R)
    if threads < 1:
        raise ValueError('threads must be positive')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                      TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
    import torch

    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    device = torch.device(device)
    if device.type not in ('cpu', 'cuda'):
        raise ValueError('device must be cuda or explicitly cpu')
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        # Leave >=4 GB of the 10 GB budget for context and non-allocator workspaces.
        total = torch.cuda.get_device_properties(device).total_memory
        get_fraction = getattr(torch.cuda, 'get_per_process_memory_fraction', None)
        previous = get_fraction(device) if get_fraction else 1.0
        torch.cuda.set_per_process_memory_fraction(min(previous, 6_000_000_000 / total), device)
        torch.cuda.reset_peak_memory_stats(device)
    try:
        with torch.inference_mode():
            return _score(name, A, R, device, student_path, panel_path)
    finally:
        if device.type == 'cuda':
            gc.collect()
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
