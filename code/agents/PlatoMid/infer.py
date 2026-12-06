"""Extract post-block subject states and native all-token greedy recall.

Predictions are teacher-forced: exact equality is equivalent to greedy prefix
recall, but tokens after the first mismatch are not free-generation outputs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get('SWAP_OUT', '/home/team06/wg/results/PlatoMid'))
MODELS = {'q15': 'Qwen2.5-1.5B', 'q3': 'Qwen2.5-3B', 'sm17': 'SmolLM2-1.7B'}
DEPTHS = (.14, .22, .30, .38, .46)
BATCH = 64


def atomic_json(path, data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False))
    temp.replace(path)


def load(m, snapshot=None):
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in {'0', '1', '5'}:
        raise RuntimeError('Select exactly one assigned GPU: 0, 1 or 5')
    torch.set_num_threads(4)
    snapshot = snapshot or os.environ.get('SWAP_SNAPSHOT')
    if not snapshot:
        org = 'HuggingFaceTB' if m == 'sm17' else 'Qwen'
        repo = Path('/home/team06/wg/hf/pub') / f'models--{org}--{MODELS[m]}'
        snapshot = str(repo / 'snapshots' / (repo / 'refs/main').read_text().strip())
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    lm, info = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.bfloat16, use_kernels=False,
        device_map={'': 'cuda:0'}, output_loading_info=True)
    for field in ('missing_keys', 'mismatched_keys', 'error_msgs'):
        if info.get(field):
            raise ValueError((m, field, info[field]))
    lm.eval()
    cfg = lm.config
    assert len(lm.model.layers) == cfg.num_hidden_layers
    return tok, lm, cfg


def facts():
    return [json.loads(s) for s in (ROOT / 'facts.jsonl').read_text().splitlines()]


def encode(tok, cfg, rows):
    # Presence of a configured BOS id does not imply it is normally inserted.
    def ids(s):
        return tok.encode(s, add_special_tokens=False)

    out = []
    for r in rows:
        sub = r['prefix'] + r['subject']
        prompt = sub + r['suffix']
        a, b, c = ids(sub), ids(prompt), ids(prompt + ' ' + r['answer'])
        if not a or a != b[:len(a)] or b != c[:len(b)] or len(b) == len(c):
            out.append(None)
            continue
        native = tok.encode(prompt, add_special_tokens=True)
        if native == b:
            offset = 0
        elif native == [tok.bos_token_id] + b:
            offset = 1
        else:
            raise ValueError('Unexpected tokenizer special-token template')
        out.append(dict(prompt=native, pos=offset + len(a) - 1, ans=c[len(b):]))
    return out


@torch.inference_mode()
def score(lm, examples, capture=(), layer=None):
    """Score (encoded host, target answer IDs, optional replacement) triples."""
    device = lm.get_input_embeddings().weight.device
    inputs = [torch.tensor(e['prompt'] + ans[:-1]) for e, ans, _ in examples]
    x = pad_sequence(inputs, batch_first=True).to(device)
    rows = torch.arange(len(inputs), device=device)
    pos = torch.tensor([e['pos'] for e, _, _ in examples], device=device)
    states = {}
    handles = []

    def hook(depth, replacement=None):
        def apply(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            if replacement is None:
                states[depth] = h[rows, pos].cpu()
            else:
                h[rows, pos] = replacement.to(h)
        return apply

    try:
        for i in capture:
            handles.append(lm.model.layers[i-1].register_forward_hook(hook(i)))
        if layer is not None:
            z = torch.stack([v for _, _, v in examples])
            handles.append(lm.model.layers[layer-1].register_forward_hook(hook(layer, z)))
        # Right padding cannot influence preceding nonpad states in a causal LM.
        h = lm.model(input_ids=x, use_cache=False).last_hidden_state
    finally:
        for handle in handles:
            handle.remove()
    ii, jj, lengths = [], [], []
    for n, (e, answer, _) in enumerate(examples):
        start = len(e['prompt']) - 1
        ii.extend([n] * len(answer))
        jj.extend(range(start, start + len(answer)))
        lengths.append(len(answer))
    pred = torch.cat([lm.lm_head(chunk).argmax(-1) for chunk in h[ii, jj].split(64)]).cpu()
    return [v.tolist() for v in pred.split(lengths)], states


@torch.inference_mode()
def extract(m, batch=BATCH, snapshot=None):
    if batch < 1:
        raise ValueError('batch must be positive')
    tok, lm, cfg = load(m, snapshot)
    rows = facts()
    encoded = encode(tok, cfg, rows)
    layers = sorted({max(1, round(f * cfg.num_hidden_layers)) for f in DEPTHS})
    keys = {l: torch.zeros(len(rows), cfg.hidden_size, dtype=torch.bfloat16) for l in layers}
    order = sorted((i for i, e in enumerate(encoded) if e),
                   key=lambda i: len(encoded[i]['prompt']) + len(encoded[i]['ans']))
    pred = [None] * len(rows)
    for start in range(0, len(order), batch):
        ids = order[start:start + batch]
        predictions, states = score(lm, [(encoded[i], encoded[i]['ans'], None) for i in ids], capture=layers)
        for i, p in zip(ids, predictions):
            pred[i] = p
        for l in layers:
            keys[l][ids] = states[l]
    known = [bool(e and e['ans'] == p) for e, p in zip(encoded, pred)]
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(keys, OUT / f'keys_{m}.pt')
    atomic_json(OUT / f'native_{m}.json', dict(
        model=m, model_class=type(lm).__name__, snapshot=cfg._name_or_path,
        layers=layers, encoded=encoded, pred=pred, known=known, torch=torch.__version__,
        sha256=hashlib.sha256((ROOT / 'facts.jsonl').read_bytes()).hexdigest(),
        peakGB=torch.cuda.max_memory_reserved() / 1e9))
    print(f'EXTRACTED {m}: known={sum(known)}/{len(rows)}; valid={len(order)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('--batch', type=int, default=BATCH)
    parser.add_argument('--snapshot', help='Explicit local model/tokenizer directory (or SWAP_SNAPSHOT)')
    args = parser.parse_args()
    extract(args.model, args.batch, args.snapshot)
