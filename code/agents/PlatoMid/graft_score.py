"""Score one Gate-2 worker's sorted(design)[worker::workers] (Qwen pair only).

SWAP_OUT/pair_A_B.json supplies ONLY the two one-based post-block depths.
A's Gate-1 keys and exact recall mask are reusable; every student (including
untouched) gets fresh means, scales, rotations, and shuffled-pair controls.
The pristine recipient supplies only oracle target-token NLLs. Design values
are not used to fit maps, choose examples, or score sources.

scores_ID.jsonl: student, teacher, cap, idx, n (number of response tokens),
student_nll and ref_nll (all sums, nats). Reduce AFTER mixing probabilities
at each position. student_swap_ID.json: train/test fact indices and a native
subject-token swap assay of the exact fact map used by the all-position graft.
"""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

import data_train
from gate import SEED, polar, predict, read_native, schedule
from infer import OUT, ROOT, atomic_json, encode, facts, load, score

NEUTRAL_SEED = 1051
NEUTRAL_LIMIT = 4096


def pieces(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


class Split:
    """Use the installed HF decoder's own masks, position embeddings and norm."""

    def __init__(self, model, depth):
        model.eval()
        # Use the adapted causal LM inside the returned object, including
        # wrappers whose .model is itself a causal LM rather than the decoder.
        # Do not unload adapters, merge weights, or disable their projections.
        lm = next((m for m in model.modules() if hasattr(m, 'lm_head') and
                   hasattr(getattr(m, 'model', None), 'layers')), None)
        if lm is None:
            raise TypeError('load_student must return a model containing an adapted causal LM')
        self.lm, self.body = lm, lm.model
        layers, norm = self.body.layers, self.body.norm
        if lm.config.model_type != 'qwen2' or any(
                t != 'full_attention' for t in getattr(lm.config, 'layer_types', ())):
            raise ValueError('Only full-attention Qwen2 decoders are supported')
        if not 0 < depth < len(layers):
            raise ValueError(f'invalid post-block splice {depth}/{len(layers)}')
        self.depth = depth
        self.low, self.high = layers[:depth], layers[depth:]
        self.identity, self.norm = torch.nn.Identity(), norm
        self.device = lm.get_input_embeddings().weight.device

    @contextmanager
    def section(self, layers, norm):
        original = self.body.layers, self.body.norm
        self.body.layers, self.body.norm = layers, norm
        try:
            yield
        finally:
            self.body.layers, self.body.norm = original

    def lower(self, ids):
        with self.section(self.low, self.identity):
            return self.body(input_ids=ids, use_cache=False).last_hidden_state

    def upper(self, h):
        with self.section(self.high, self.norm):
            return self.body(inputs_embeds=h, use_cache=False).last_hidden_state

    def check_restitch(self, ids):
        native = self.body(input_ids=ids, use_cache=False).last_hidden_state
        if not torch.equal(native, self.upper(self.lower(ids))):
            raise ValueError('native split/rejoin differs from unsplit decoder')


class Support:
    def __init__(self, tok_a, tok_s, device):
        vocab = tok_s.get_vocab()
        if tok_a.get_vocab() != vocab:
            raise ValueError('grafts require identical token -> ID mappings')
        # Equal vocabularies alone would not detect two different BPE merges.
        def encoding(tok):
            cfg = json.loads(tok.backend_tokenizer.to_str())
            return {k: v for k, v in cfg.items() if k not in ('padding', 'truncation')}
        if encoding(tok_a) != encoding(tok_s):
            raise ValueError('donor and recipient have different token encodings')
        ids = sorted(set(vocab.values()))
        if not ids or ids[0] < 0:
            raise ValueError('empty or invalid tokenizer support')
        self.size, self.maximum = len(ids), ids[-1]
        self.subset = None if ids == list(range(self.size)) else torch.tensor(ids, device=device)
        self.ranks = torch.full((self.maximum + 1,), -1, dtype=torch.long)
        self.ranks[ids] = torch.arange(self.size)
        self.pad = ids[0]  # right padding only; no valid token can attend to a pad

    def check_model(self, lm):
        if min(lm.get_input_embeddings().weight.shape[0], lm.lm_head.weight.shape[0]) <= self.maximum:
            raise ValueError('tokenizer ID missing from input embedding or LM head')

    def nll(self, lm, h, batch):
        # lm_head is applied only to response prediction positions, in bounded
        # chunks. Never normalize over the model-specific padded vocabulary.
        selected = h[batch.i, batch.j]
        loss = []
        for s, y in zip(selected.split(128), batch.y.split(128), strict=True):
            logits = lm.lm_head(s)
            valid = (logits[:, :self.size] if self.subset is None else
                     logits.index_select(1, self.subset))
            loss.append(F.cross_entropy(valid.float(), y, reduction='none'))
        return torch.cat(loss)


@dataclass
class Batch:
    rows: list
    ids: torch.Tensor
    i: torch.Tensor
    j: torch.Tensor
    y: torch.Tensor
    counts: list


def batches(records, size, support, device):
    keys = [(r['teacher'], r['cap'], r['idx']) for r in records]
    if not keys or len(set(keys)) != len(keys) or any(not 40 <= k[2] <= 59 for k in keys):
        raise ValueError('expected unique held-out (teacher,cap,idx) rows at indices 40..59')
    for rows in pieces(sorted(records, key=lambda r: len(r['ids'])), size):
        xs, counts, i, j, ys = [], [], [], [], []
        for b, r in enumerate(rows):
            z, start = torch.as_tensor(r['ids'], dtype=torch.long), r['start']
            if z.ndim != 1 or not 0 < start < len(z):
                raise ValueError(f'invalid response boundary in {r["teacher"], r["cap"], r["idx"]}')
            if z.min() < 0 or z.max() > support.maximum or (support.ranks[z] < 0).any():
                raise ValueError('example contains a non-tokenizer ID')
            n = len(z) - start
            xs.append(z[:-1]); counts.append(n)
            i.extend([b] * n); j.extend(range(start - 1, len(z) - 1))
            ys.append(support.ranks[z[start:]])
        yield Batch(rows, pad_sequence(xs, batch_first=True, padding_value=support.pad).to(device),
                    torch.tensor(i, device=device), torch.tensor(j, device=device),
                    torch.cat(ys).to(device), counts)


# The supplied PlatoScale/neutral.jsonl is Gutenberg prose. These independent
# scripted user/assistant conversations contain neither teacher completions nor
# Gate-1 fact examples. Split by whole chat before sampling token positions.
_DIALOG = (
    ('Where could I put the {thing} before {name} arrives?',
     'Try the {place}. Keep it in plain sight so that you can find it without moving anything else.'),
    ('Can you write a quick reminder about the {thing}?',
     'Here is a short note: {name}, please bring the {thing} on {day}. Thanks for remembering!'),
    ('I want a label for a box containing a {thing}. Any ideas?',
     'A simple label like “{color} {thing}” should work. Write it on two sides so you can read it when the boxes are stacked.'),
    ('How do I ask {name} to meet me on {day} without sounding abrupt?',
     'You could say, “Would you like to meet on {day}? I will be near the {place}, but I am happy to meet somewhere else.”'),
    ('Help me plan a short break on {day}.',
     'First, set the {thing} aside. Take a walk with {name}, then spend a few quiet minutes at the {place} before going back.'),
    ('I found a {color} {thing} by the {place}. What should my notice say?',
     'Found on {day}: one {thing}. If you think it is yours, describe it to {name} so it can be returned.'),
    ('What could I draw on a postcard for {name}?',
     'Sketch the {place} in pencil, then add a little {color} ink. There will still be room for a handwritten greeting.'),
    ('Can you make a checklist for packing my {thing}?',
     'Check that the {thing} is clean and dry. Wrap it, put it in the {color} bag, and leave the bag beside the door.'),
    ('What is a friendly way to thank {name} for lending me a {thing}?',
     'Try this: I appreciate you lending me your {thing}. It was just what I needed! I can bring it back on {day}.'),
    ('Pick a setting for a short scene that includes a {thing}.',
     'Picture a quiet {place} just after sunrise. A {color} ribbon is tied around the {thing}, and no one knows who left it there.'),
    ('Could you suggest a heading for my {day} notes?',
     'Start with “{day} at the {place}.” Under the heading, jot down what went well and one thing to remember next time.'),
    ('What should I ask before borrowing a {thing} from {name}?',
     'Ask when they need it back and whether it needs special care. Agree on a place to return it, such as the {place}.'),
)
_WORDS = dict(thing='notebook umbrella basket scarf postcard lantern folder blanket radio apron brush mug'.split(),
              name='Sam Nora Devon Alex Robin Morgan Jesse June Ellis Taylor'.split(),
              color='red orange yellow green blue purple brown silver cream indigo'.split(),
              place='workshop desk counter garden studio library bench courtyard foyer porch'.split(),
              day='Monday Tuesday Wednesday Thursday Friday Saturday Sunday'.split())


def neutral_inputs(tok, batch_size, device, pad):
    rng = random.Random(NEUTRAL_SEED)
    chats, positions = [], []
    for ix in range(288):
        words = {k: rng.choice(options) for k, options in _WORDS.items()}
        if ix % 5 == 0:  # reserved chats are never used by either fit
            continue
        q, a = (s.format(**words) for s in _DIALOG[ix % len(_DIALOG)])
        # Match the training/scoring envelope and its explicit response boundary.
        # Base tokenizer snapshots need not ship a conversational template.
        prefix = tok.encode(f'System: \nUser: {q}\nAssistant:\n', add_special_tokens=False)
        z = prefix + tok.encode(a, add_special_tokens=False)
        if len(z) <= len(prefix):
            raise ValueError('empty neutral assistant response')
        # Actual assistant content tokens, NOT header/prompt/pad/end-turn tokens.
        positions.extend((len(chats), j) for j in range(len(prefix), len(z)))
        chats.append(torch.tensor(z))
    selected = set(rng.sample(positions, min(NEUTRAL_LIMIT, len(positions))))
    for offset in range(0, len(chats), batch_size):
        part = chats[offset:offset + batch_size]
        take = [(i, j) for i, z in enumerate(part) for j in range(len(z)) if (offset + i, j) in selected]
        if take:
            ii, jj = zip(*take)
            yield (pad_sequence(part, batch_first=True, padding_value=pad).to(device),
                   torch.tensor(ii, device=device), torch.tensor(jj, device=device))


def neutral_states(split, inputs):
    return torch.cat([split.lower(z)[i, j] for z, i, j in inputs])


@dataclass
class Transport:
    src: torch.Tensor
    dst: torch.Tensor
    scale: float
    rot: torch.Tensor
    shuffle: torch.Tensor

    def apply(self, h, reverse=False, shuffled=False):
        r = self.shuffle if shuffled else self.rot
        if reverse:
            v = ((h.float() - self.dst) @ r.T) / self.scale + self.src
        else:
            v = ((h.float() - self.src) @ r) * self.scale + self.dst
        return v.to(h.dtype)


def fit(x, y, seed):
    if len(x) < 2 or len(x) != len(y):
        raise ValueError(f'need aligned training states; got {len(x)} and {len(y)}')
    x, y = x.float(), y.float()
    src, dst = x.mean(0), y.mean(0)
    x, y = x - src, y - dst
    scale = (y.norm() / x.norm()).item()
    if not 0 < scale < math.inf:
        raise ValueError('degenerate alignment train set')
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    if torch.equal(perm, torch.arange(len(x))):
        perm = perm.roll(1)
    return Transport(src, dst, scale, polar(x, y), polar(x, y[perm.to(y.device)]))


def fit_and_probe(student_id, s, rows, native, a_keys, a_depth, batch_size, metadata):
    enc = native['encoded']  # same tokenizer; verified against current tokenizer at startup
    candidates = sorted((i for i, r in enumerate(rows) if r['split'] in ('train', 'test') and native['known'][i]),
                        key=lambda i: len(enc[i]['prompt']) + len(enc[i]['ans']))
    joint, s_keys = [], {}
    for ids in pieces(candidates, batch_size):
        triples = [(enc[i], enc[i]['ans'], None) for i in ids]
        predictions, captured = score(s.lm, triples, capture=[s.depth])
        for i, pred, key in zip(ids, predictions, captured[s.depth], strict=True):
            if pred == enc[i]['ans']:
                joint.append(i)
                s_keys[i] = key
    train = sorted(i for i in joint if rows[i]['split'] == 'train')
    test = sorted(i for i in joint if rows[i]['split'] == 'test')
    if len(train) < 2:
        raise ValueError(f'{student_id}: insufficient mutual train facts: {len(train)}')
    m = fit(a_keys[train].to(s.device), torch.stack([s_keys[i] for i in train]).to(s.device), SEED)
    pairs = schedule(rows, test, enc)
    predictions = {}
    if pairs:
        source = [i for i, _ in pairs]
        query = a_keys[source].to(s.device)
        for method, keys in [('rot', m.apply(query)), ('shuffle', m.apply(query, shuffled=True)),
                             ('self', torch.stack([s_keys[i] for i in source]))]:
            predictions[method] = predict(s.lm, enc, pairs, batch_size, s.depth, keys)
    results = []
    hits = dict(rot=0, self=0, shuffle=0)
    for k, (i, j) in enumerate(pairs):
        target = enc[i]['ans']
        preds = {name: p[k] for name, p in predictions.items()}
        for name, p in preds.items():
            hits[name] += int(p == target)
        results.append(dict(src=i, dst=j, target=target, host=enc[j]['ans'], pred=preds))
    atomic_json(OUT / f'student_swap_{student_id}.json', dict(
        student=student_id, **metadata, layers=[a_depth, s.depth], fact_shuffle_seed=SEED,
        train=train, joint_test=test, ntrain=len(train), scale=m.scale, n=len(pairs), k=hits, test=results))
    return m


def score_student(student_id, s, a, support, cached, maps):
    dest = OUT / f'scores_{student_id}.jsonl'
    temp = dest.with_suffix('.jsonl.tmp')
    with temp.open('w', encoding='utf-8') as out:
        for batch, donor_lower_cpu, direct, oracle in cached:
            ha, hs = donor_lower_cpu.to(s.device), s.lower(batch.ids)
            ls = support.nll(s.lm, s.upper(hs), batch)
            lp = direct.to(s.device)
            values = dict(student_nll=ls, none=torch.zeros_like(ls), direct=lp, oracle=oracle.to(s.device))
            for family, m in maps.items():
                for shuf in (False, True):
                    # Replace every post-block position BEFORE running the upper
                    # decoder. The response-only slice is solely a head optimization.
                    a_to_s = support.nll(s.lm, s.upper(m.apply(ha, shuffled=shuf)), batch)
                    s_to_a = support.nll(a.lm, a.upper(m.apply(hs, reverse=True, shuffled=shuf)), batch)
                    if not shuf:
                        values[f'{family}_a_to_s'] = a_to_s
                        values[f'{family}_s_to_a'] = s_to_a
                    key = f'mix_{family}' + ('_shuf' if shuf else '')
                    values[key] = math.log(3) - torch.logsumexp(-torch.stack((lp, a_to_s, s_to_a)), dim=0)
            values['uniform'] = math.log(3) - torch.logaddexp(-lp, torch.full_like(lp, math.log(2 / support.size)))
            losses = torch.stack(list(values.values())).cpu().split(batch.counts, dim=1)
            for r, n, matrix in zip(batch.rows, batch.counts, losses, strict=True):
                sums = dict(zip(values, matrix.sum(1, dtype=torch.float64).tolist(), strict=True))
                item = dict(student=student_id, teacher=r['teacher'], cap=r['cap'], idx=r['idx'], n=n,
                            student_nll=sums.pop('student_nll'), ref_nll=sums)
                out.write(json.dumps(item, allow_nan=False, separators=(',', ':')) + '\n')
    temp.replace(dest)


@torch.inference_mode()
def run(args):
    if not 0 <= args.worker < args.workers or min(args.batch, args.fact_batch) < 1:
        raise ValueError('require 0 <= worker < workers and positive batch sizes')
    if args.donor == args.recipient or os.environ.get('SWAP_SNAPSHOT'):
        raise ValueError('specify distinct Qwen model IDs and unset single-model SWAP_SNAPSHOT')
    design = json.loads((OUT / 'design.json').read_text())
    if design.get('untouched') != {} or any(not s or Path(s).name != s for s in design):
        raise ValueError('invalid student IDs or missing untouched:{}')
    assigned = sorted(design)[args.worker::args.workers]
    if not assigned:
        return
    # Gate 1 contributes two block indices only, never base rotation weights.
    da, ds = json.loads((OUT / f'pair_{args.donor}_{args.recipient}.json').read_text())['layers']
    rows = facts()
    digest = hashlib.sha256((ROOT / 'facts.jsonl').read_bytes()).hexdigest()
    native, a_matrices = read_native(args.donor, rows, digest)
    a_keys = a_matrices[da]
    del a_matrices
    tok_a, donor, cfg_a = load(args.donor)
    tok, oracle, cfg_b = load(args.recipient)
    torch.set_float32_matmul_precision('highest')  # match Gate 1 polar and map application
    a = Split(donor, da)
    support = Support(tok_a, tok, a.device)
    support.check_model(donor); support.check_model(oracle)
    if encode(tok, cfg_b, rows) != native['encoded'] or cfg_a.hidden_size != a_keys.shape[1]:
        raise ValueError('donor key artifact does not match current facts/encoding/width')
    eval_batches = list(batches(data_train.examples(tok, 'test'), args.batch, support, a.device))
    probe = eval_batches[0].ids[:1, :16]
    a.check_restitch(probe)
    cached = []
    for b in eval_batches:
        ha = a.lower(b.ids)
        lp = support.nll(donor, a.upper(ha), b)
        # Oracle is an isolated native forward. No base hidden state is retained.
        lb = support.nll(oracle, oracle.model(input_ids=b.ids, use_cache=False).last_hidden_state, b)
        cached.append((b, ha.cpu(), lp.cpu(), lb.cpu()))
    del oracle
    neutral = list(neutral_inputs(tok, args.batch, a.device, support.pad))
    neutral_a = neutral_states(a, neutral)
    metadata = dict(donor=args.donor, recipient=args.recipient, sha256=digest,
                    neutral_corpus='synthetic-dialog-v1', neutral_seed=NEUTRAL_SEED,
                    neutral_train_positions=len(neutral_a), vocab_support=support.size)
    for student_id in assigned:
        # Always start from a pristine checkpoint: custom adapters may merge or
        # mutate in place; the helper's returned model is authoritative.
        _, fresh, _ = load(args.recipient)
        adapted = data_train.load_student(fresh, student_id)
        s = Split(adapted, ds)
        support.check_model(s.lm)
        s.check_restitch(probe)
        fact = fit_and_probe(student_id, s, rows, native, a_keys, da, args.fact_batch, metadata)
        resp = fit(neutral_a, neutral_states(s, neutral), NEUTRAL_SEED)
        score_student(student_id, s, a, support, cached, dict(fact=fact, resp=resp))
        print(f'SCORED {student_id}: {len(cached)} batches', flush=True)
        del s, adapted, fresh, fact, resp


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--donor', required=True, choices=('q3', 'q15'))
    p.add_argument('--recipient', required=True, choices=('q3', 'q15'))
    p.add_argument('--worker', type=int, required=True)
    p.add_argument('--workers', type=int, required=True)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--fact-batch', type=int, default=32)
    run(p.parse_args())
