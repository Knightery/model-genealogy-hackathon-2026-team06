"""Gate 2 only: balanced, reversible LoRA students of the recipient checkpoint.

After Gate 1 passes: python data_train.py train --recipient q15 --worker 0 --workers 3
Run each worker in a separate process on its assigned GPU. SWAP_OUT is shared;
use a separate output directory for each recipient/experiment. No work on import.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get('SWAP_OUT', '/home/team06/wg/results/PlatoMid'))
RAW = Path(os.environ.get('FUNCGRAD_DATA', ROOT.parent / 'FuncGrad' / 'data'))
CAPS = ('IF', 'agentic', 'math', 'reasoning')
TEACHERS = ('large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron')
SEEDS = (701, 702, 703)
PROMPT_TOKENS, ANSWER_TOKENS = 384, 64
RANK, ALPHA = 8, 16
BATCH, EPOCHS, LR = 4, 2, 2e-4
TARGETS = ('q_proj', 'v_proj')


def design():
    # Each of the first eight recipes uses every column of a cyclic square
    # once per capability. The ninth is distinct, not a repeated recipe.
    offsets = (0, 1, 3, 4)
    recipes = [tuple((r + j) % 8 for j in offsets) for r in range(8)] + [(5, 2, 7, 0)]
    return {'untouched': {}, **{
        f'r{r}s{s}': dict(zip(CAPS, (TEACHERS[i] for i in recipe), strict=True))
        for r, recipe in enumerate(recipes) for s in range(len(SEEDS))}}


def _json_bytes(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False).encode()


def _sha(data):
    return hashlib.sha256(_json_bytes(data)).hexdigest()


def _publish(path, writer):
    """Publish a complete file, never overwrite a concurrent worker's output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name) as f:
        writer(f)
        f.flush()
        try:
            os.link(f.name, path)
        except FileExistsError:
            return False
    return True


def _publish_json(path, obj):
    if not _publish(path, lambda f: f.write(_json_bytes(obj) + b'\n')):
        if json.loads(path.read_text()) != obj:
            raise ValueError(f'Conflicting {path}; use a fresh SWAP_OUT')


def _prompts():
    # The numeric suffix of the ID restarts by dataset, not capability. Only
    # ordinal position *within capability* in this manifest defines the split.
    path = RAW / 'prompts' / 'all.json'
    groups = {c: [] for c in CAPS}
    seen = set()
    for p in json.loads(path.read_text()):
        pid = p['id']
        if pid in seen or not p['user'].strip() or Path(pid).name != pid:
            raise ValueError(f'Invalid or duplicated prompt ID in {path}: {pid!r}')
        seen.add(pid)
        groups[p['cap']].append(p)
    if any(len(ps) != 60 for ps in groups.values()):
        raise ValueError(f'Expected exactly 60 canonical prompts per capability in {path}')
    return groups


def _answer(teacher, cap, pid):
    path = RAW / 'teacher_out' / f'{teacher}__{pid}.json'
    d = json.loads(path.read_text())  # Missing file is corruption, not an empty answer.
    if (d['teacher'], d['cap'], d['id']) != (teacher, cap, pid):
        raise ValueError(f'Wrong teacher record in {path}')
    for field in ('reasoning', 'content'):
        text = (d[field] or '').strip()
        if text:
            return field, text
    return 'empty', ''  # Some tool calls have no saved textual payload.


def _prepare(tok):
    """Read all 1,920 original cells. Never use the incomplete scale cache.

    Split first. For each split use only complete eight-way prompt panels;
    unavailable responses are neither imputed nor shifted to a different ID.
    Reject training-user or displayed-token duplicates from the test side only.
    """
    groups = _prompts()
    splits = {'train': range(40), 'test': range(40, 60)}
    data = {split: [] for split in splits}
    indices = {split: {c: [] for c in CAPS} for split in splits}
    dropped, source_counts = [], Counter()
    train_users, train_prefixes = set(), set()
    encode = lambda text: tok.encode(text, add_special_tokens=False)
    for split, idxs in splits.items():
        for cap in CAPS:
            for idx in idxs:
                p = groups[cap][idx]
                user = p['user'].strip()
                prefix = encode(f"System: {p['system'] or ''}\nUser: {user}\nAssistant:\n")[-PROMPT_TOKENS:]
                if not prefix:
                    raise ValueError(f"Empty encoded prompt {p['id']}")
                user_key, prefix_key = ' '.join(user.casefold().split()), tuple(prefix)
                reasons = []
                if split == 'train':
                    train_users.add(user_key)
                    train_prefixes.add(prefix_key)
                else:
                    if user_key in train_users:
                        reasons.append('repeated training user text')
                    if prefix_key in train_prefixes:
                        reasons.append('repeated training prompt tokens')
                panel = []
                for t in TEACHERS:
                    field, text = _answer(t, cap, p['id'])
                    source_counts[f'{split}/{cap}/{t}/{field}'] += 1
                    if not text:
                        reasons.append(f'no response text: {t}')
                        continue
                    ans = encode(text)[:ANSWER_TOKENS]
                    if not ans:
                        raise ValueError(f"No tokens for nonempty answer: {t}/{p['id']}")
                    panel.append(dict(ids=prefix + ans, start=len(prefix), teacher=t, cap=cap, idx=idx))
                if reasons:
                    dropped.append(dict(split=split, cap=cap, idx=idx, id=p['id'], reasons=reasons))
                else:
                    data[split].extend(panel)
                    indices[split][cap].append(idx)
            if not indices[split][cap]:
                raise ValueError(f'No complete eight-way panels for {split}/{cap}')
    manifest = dict(source='FuncGrad/data/prompts/all.json + teacher_out; reasoning then content',
                    indices=indices, dropped=dropped, raw_field_counts=dict(source_counts),
                    rows={k: len(v) for k, v in data.items()},
                    rows_per_cap={k: {c: 8 * len(v[c]) for c in CAPS} for k, v in indices.items()},
                    tokens_sha256={k: _sha(rows) for k, rows in data.items()},
                    prompt_tail_tokens=PROMPT_TOKENS, response_head_tokens=ANSWER_TOKENS,
                    tokenization='separate prompt/answer; no added specials or EOS',
                    loss='causal answer-only cross-entropy, mean over answer tokens per example then over batch')
    return data, manifest


def examples(tok, split):
    """Flat recipient-token rows; ids[:start] is prompt, ids[start:] is answer."""
    if split not in ('train', 'test'):
        raise ValueError("split must be 'train' or 'test'")
    data, _ = _prepare(tok)
    return data[split]


class _LoRA(nn.Module):
    """Unmerged q/v delta (alpha/r) BA; retain original projection bit-for-bit."""
    def __init__(self, base):
        super().__init__()
        self.base = base
        opts = dict(device=base.weight.device, dtype=torch.float32)
        self.A = nn.Parameter(torch.empty(RANK, base.in_features, **opts))
        self.B = nn.Parameter(torch.zeros(base.out_features, RANK, **opts))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        low = F.linear(x, self.A.to(x.dtype))
        return self.base(x) + F.linear(low, self.B.to(x.dtype)) * (ALPHA / RANK)


def _targets(model):
    for i, layer in enumerate(model.model.layers):
        for attr in TARGETS:
            yield f'model.layers.{i}.self_attn.{attr}', layer.self_attn, attr


def _clear(model):
    for _, attention, attr in _targets(model):
        proj = getattr(attention, attr)
        if isinstance(proj, _LoRA):
            setattr(attention, attr, proj.base)


def _install(model):
    adapters = {}
    for key, attention, attr in _targets(model):
        proj = getattr(attention, attr)
        if not isinstance(proj, nn.Linear):
            raise TypeError(f'{key} is not a fresh recipient linear projection: {type(proj)}')
        adapters[key] = _LoRA(proj)
        setattr(attention, attr, adapters[key])
    if not adapters:
        raise ValueError('No target attention projections')
    return adapters


def _path(sid):
    return OUT / 'adapters' / f'{sid}.pt'


def _base(model):
    cfg = model.config
    return dict(snapshot=str(cfg._name_or_path), model_type=cfg.model_type,
                hidden=cfg.hidden_size, layers=cfg.num_hidden_layers, vocab=cfg.vocab_size)


def _spec(model, sid):
    return dict(format=1, student_id=sid, base=_base(model), sources=design()[sid],
                seed=SEEDS[int(sid[-1])], rank=RANK, alpha=ALPHA, targets=list(TARGETS),
                epochs=EPOCHS, batch_size=BATCH, optimizer='AdamW', lr=LR, weight_decay=0., clip_norm=1.)


def load_student(model, student_id):
    """Switch the loaded recipient in place; 'untouched' restores original B.

    Adapter branches stay unmerged, so repeated switching has no roundoff drift.
    Scoring callers need no PEFT and may ignore the return value.
    """
    if student_id not in design():
        raise KeyError(student_id)
    if student_id == 'untouched':
        _clear(model)
        return model.eval()
    ckpt = torch.load(_path(student_id), map_location='cpu', weights_only=True)
    if ckpt['spec'] != _spec(model, student_id):
        raise ValueError(f'Wrong recipient or training specification for {student_id}')
    _clear(model)
    try:
        mods = _install(model)
        state = ckpt['adapters']
        if mods.keys() != state.keys():
            raise ValueError(f'Adapter target mismatch for {student_id}')
        with torch.no_grad():
            for name, m in mods.items():
                for attr in ('A', 'B'):
                    src, dest = state[name][attr], getattr(m, attr)
                    if src.shape != dest.shape:
                        raise ValueError(f'Adapter shape mismatch for {name}.{attr}')
                    dest.copy_(src)
                    dest.requires_grad_(False)
    except Exception:
        _clear(model)
        raise
    return model.eval()


def _loss(model, rows):
    # Right padding cannot affect earlier states of a causal decoder. Only run
    # the vocabulary head at nonpad positions that predict an answer token.
    width = max(len(r['ids']) - 1 for r in rows)
    inputs = torch.zeros((len(rows), width), dtype=torch.long)
    positions, labels, lengths = [], [], []
    for b, r in enumerate(rows):
        ids, start = r['ids'], r['start']
        inputs[b, :len(ids)-1] = torch.tensor(ids[:-1])
        positions.extend(range(b * width + start - 1, b * width + len(ids) - 1))
        labels.extend(ids[start:])
        lengths.append(len(ids) - start)
    device = model.get_input_embeddings().weight.device
    h = model.model(input_ids=inputs.to(device), use_cache=False).last_hidden_state
    h = h.flatten(0, 1).index_select(0, torch.tensor(positions, device=device))
    logits = model.lm_head(h)
    nll = F.cross_entropy(logits.float(), torch.tensor(labels, device=logits.device), reduction='none')
    return torch.stack([v.mean() for v in nll.split(lengths)]).mean()


def _train_one(model, sid, rows, manifest):
    spec = _spec(model, sid)
    recipe = spec['sources']
    selected = [r for r in rows if r['teacher'] == recipe[r['cap']]]
    expected = {(c, i) for c in CAPS for i in manifest['indices']['train'][c]}
    if (len(selected) != len(expected) or {(r['cap'], r['idx']) for r in selected} != expected
            or any(not 0 <= r['idx'] < 40 for r in selected)):
        raise ValueError(f'Invalid training slice for {sid}')
    fingerprint = _sha(selected)
    path = _path(sid)
    if path.exists():
        old = torch.load(path, map_location='cpu', weights_only=True)
        if old['spec'] != spec or old['train_rows_sha256'] != fingerprint:
            raise ValueError(f'Stale adapter at {path}; use a fresh SWAP_OUT')
        print(f'EXISTS {sid}', flush=True)
        return
    rng = random.Random(spec['seed'])
    torch.manual_seed(spec['seed'])
    _clear(model)
    model.requires_grad_(False).train()
    try:
        mods = _install(model)
        params = [p for m in mods.values() for p in (m.A, m.B)]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.)
        log = []
        for epoch in range(EPOCHS):
            order = selected.copy()
            rng.shuffle(order)
            for offset in range(0, len(order), BATCH):
                batch = order[offset:offset+BATCH]
                opt.zero_grad(set_to_none=True)
                loss = _loss(model, batch)
                if not loss.isfinite().item():
                    raise FloatingPointError(f'Nonfinite loss for {sid}')
                loss.backward()
                norm = nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                log.append(dict(epoch=epoch+1, loss=loss.item(), grad_norm=norm.item(),
                                rows=[(r['cap'], r['idx']) for r in batch]))
        state = {key: {attr: getattr(m, attr).detach().cpu() for attr in ('A', 'B')}
                 for key, m in mods.items()}
        if not any(torch.count_nonzero(t['B']).item() for t in state.values()):
            raise RuntimeError(f'No LoRA updates for {sid}')
        ckpt = dict(spec=spec, train_rows_sha256=fingerprint, adapters=state, steps=log)
        if not _publish(path, lambda f: torch.save(ckpt, f)):
            raise FileExistsError(f'Overlapping workers trying to train {sid}')
    finally:
        _clear(model)
        model.eval()
    print(f'TRAINED {sid}: {len(selected)} train rows x {EPOCHS} epochs, {len(log)} updates', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', choices=['train'], default='train')
    parser.add_argument('--recipient', required=True, choices=('q15', 'q3', 'sm17'))
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers <= 27:
        parser.error('require 0 <= worker < workers <= 27')
    from infer import load
    tok, model, _ = load(args.recipient)
    data, manifest = _prepare(tok)
    manifest.update(recipient=args.recipient, base=_base(model), epochs=EPOCHS, batch_size=BATCH,
                    lr=LR, rank=RANK, alpha=ALPHA, targets=list(TARGETS), seeds=list(SEEDS))
    recipes = design()
    _publish_json(OUT / 'design.json', recipes)
    _publish_json(OUT / 'data_manifest.json', manifest)
    ids = sorted(s for s in recipes if s != 'untouched')
    for sid in ids[args.worker::args.workers]:
        _train_one(model, sid, data['train'], manifest)


if __name__ == '__main__':
    main()
