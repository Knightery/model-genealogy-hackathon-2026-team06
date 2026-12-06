"""Lone-student inference for compatible Llama HF models. No ground-truth inputs.

Both tokenizers must implement the same segmentation and token IDs. For a different
vocabulary use direct.py and compare exact strings, not the same integer token IDs.
Each named target gets its own neutral-only fit. Only immutable panel computations
are cached between targets. Tested with transformers 5.26; use --device cuda on GPU.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer


def rows(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenizer_fingerprint(tok):
    t = json.loads(tok.backend_tokenizer.to_str())
    return {k: v for k, v in t.items() if k not in ('padding', 'truncation')}


class Split:
    def __init__(self, model_id, layer, device):
        self.lm = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, attn_implementation='sdpa').eval().to(device)
        cfg = self.lm.config
        if cfg.model_type not in ('llama', 'qwen2') or any(
                t != 'full_attention' for t in (getattr(cfg, 'layer_types', None) or [])):
            raise ValueError('This splice supports standard full-attention Llama/Qwen2 decoders only')
        self.body = self.lm.model
        self.full = self.body.layers
        self.norm = self.body.norm
        self.k = round(0.30 * len(self.full)) if layer is None else layer
        if not 0 < self.k < len(self.full):
            raise ValueError('splice must leave at least one decoder block on each side')
        self.low = self.full[:self.k]
        self.high = self.full[self.k:]
        self.device = device

    @contextmanager
    def section(self, layers, norm):
        self.body.layers, self.body.norm = layers, norm
        try:
            yield
        finally:
            self.body.layers, self.body.norm = self.full, self.norm

    # Right padding only. Causal attention means trailing pads cannot affect any
    # valid position. No KV cache; each half computes positions from 0 as usual.
    def lower(self, ids):
        with self.section(self.low, nn.Identity()):
            return self.body(input_ids=ids, use_cache=False).last_hidden_state

    def upper(self, h):
        with self.section(self.high, self.norm):
            return self.body(inputs_embeds=h, use_cache=False).last_hidden_state

    def parity(self, ids):
        full = self.body(input_ids=ids, use_cache=False).last_hidden_state
        splice = self.upper(self.lower(ids))
        err = (full - splice).abs().max().item()
        if err != 0:
            raise ValueError(f'native re-stitch does not reproduce full forward: {err}')
        return err

    def nll(self, h, b):
        # Predict the first answer token at the final prompt position. Apply the
        # (tied) LM head only at scored positions, never to pads or input labels.
        selected = self.upper(h)[b.i, b.j]
        chunks = []
        for x, y in zip(selected.split(256), b.targets.split(256)):
            chunks.append(F.cross_entropy(self.lm.lm_head(x).float(), y, reduction='none'))
        return torch.cat(chunks)


@dataclass
class Batch:
    rows: list
    ids: torch.Tensor
    i: torch.Tensor
    j: torch.Tensor
    targets: torch.Tensor
    counts: list


def eval_batches(tok, records, size, device):
    enc = lambda x: tok.encode(x, add_special_tokens=False)
    xs = [(r, enc(r['prompt']), enc(r['answer'])) for r in records]
    xs.sort(key=lambda item: len(item[1]) + len(item[2]))
    for start in range(0, len(xs), size):
        piece = xs[start:start+size]
        seqs, i, j, ys = [], [], [], []
        for n, (r, p, a) in enumerate(piece):
            if not p or not a:
                raise ValueError(f"Empty tokenized segment in {r['id']}")
            seqs.append(torch.tensor(p + a[:-1]))
            i.extend([n] * len(a)); ys.extend(a)
            j.extend(range(len(p)-1, len(p)-1+len(a)))
        yield Batch([r for r, _, _ in piece], pad_sequence(seqs, batch_first=True).to(device),
                    *[torch.tensor(v, device=device) for v in (i, j, ys)],
                    [len(a) for _, _, a in piece])


def neutral_inputs(tok, texts, size, device):
    chunks = []
    for i in range(0, len(texts), size):
        z = [torch.tensor(tok.encode(t, add_special_tokens=False)[:48]) for t in texts[i:i+size]]
        if any(len(x) == 0 for x in z):
            raise ValueError('empty neutral text')
        ids = pad_sequence(z, batch_first=True).to(device)
        keep = torch.arange(ids.shape[1], device=device) < torch.tensor([len(x) for x in z], device=device)[:, None]
        chunks.append((ids, keep))
    return chunks


def states(model, chunks):
    return torch.cat([model.lower(ids)[keep].float() for ids, keep in chunks])


@dataclass
class Map:
    src: torch.Tensor
    dst: torch.Tensor
    rot: torch.Tensor
    scale: torch.Tensor

    def __call__(self, x):
        return (self.dst + ((x.float() - self.src) @ self.rot) * self.scale).to(x.dtype)

    def quality(self, x, y):
        pred = self(x) - self.dst
        true = y - self.dst
        # Destroy correspondence on holdout (same trained map & state marginal).
        perm = torch.randperm(len(pred), generator=torch.Generator().manual_seed(443)).to(x.device)
        return {'centered_cosine': F.cosine_similarity(pred, true).mean().item(),
                'shuffled_cosine': F.cosine_similarity(pred[perm], true).mean().item(),
                'r2_fit_mean_baseline': (1 - (true-pred).square().sum()/true.square().sum()).item(),
                'scale': self.scale.item()}


def fit(panel, student):
    mp, ms = panel.mean(0), student.mean(0)
    p, s = panel-mp, student-ms
    # Row-vector convention; rectangular semi-orthogonal map, not ridge or a
    # coordinatewise normalization. Frobenius ratio uses unprojected states.
    u, _, vh = torch.linalg.svd(p.T @ s, full_matrices=False)
    r = u @ vh
    scale = s.norm() / p.norm()
    return Map(mp, ms, r, scale), Map(ms, mp, r.T, 1/scale)


CAPITALS = {'France':'Paris','Germany':'Berlin','Italy':'Rome','Spain':'Madrid',
            'Japan':'Tokyo','China':'Beijing','Russia':'Moscow','Egypt':'Cairo',
            'Greece':'Athens','Austria':'Vienna','Portugal':'Lisbon','Ireland':'Dublin',
            'Finland':'Helsinki','Sweden':'Stockholm','Norway':'Oslo','Denmark':'Copenhagen',
            'Canada':'Ottawa','Australia':'Canberra','Belgium':'Brussels','Poland':'Warsaw',
            'Thailand':'Bangkok','Hungary':'Budapest','Argentina':'Buenos Aires','Peru':'Lima'}


def swap_probe(tok, panel, student, ps):
    # Held out from map fitting and teacher scoring. First answer token only.
    enc = lambda x: tok.encode(x, add_special_tokens=False)
    known = []
    for place, capital in CAPITALS.items():
        part = enc('The capital of ' + place)
        ids = enc('The capital of ' + place + ' is')
        assert ids[:len(part)] == part
        ids = torch.tensor([ids], device=panel.device)
        p, s = panel.lower(ids), student.lower(ids)
        target = enc(' ' + capital)[0]
        preds = [m.lm.lm_head(m.upper(h)[:, -1]).argmax().item() for m, h in [(panel,p),(student,s)]]
        if preds == [target, target]:
            known.append((place, len(part)-1, target, p, s))
    hits = []
    for ix, (name, pos, own, _, recip) in enumerate(known):
        donor, dpos, targ, dp, ds = known[(ix+1) % len(known)]
        if targ == own:
            continue
        res = {'recipient':name, 'donor':donor, 'answer_id':targ, 'unchanged':own}
        for label, key in [('mapped', ps(dp[:, dpos])), ('self', ds[:, dpos])]:
            h = recip.clone(); h[:, pos] = key
            res[label] = student.lm.lm_head(student.upper(h)[:,-1]).argmax().item()
        hits.append(res)
    return {'total_facts':len(CAPITALS), 'mutually_known':[e[0] for e in known], 'swaps':hits}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student', action='append', required=True, metavar='NAME=HF_PATH_OR_ID')
    p.add_argument('--panel', required=True); p.add_argument('--neutral', required=True)
    p.add_argument('--data', required=True, help='JSONL: teacher,cap,id,prompt,answer; optional index (40..59 evaluated)')
    p.add_argument('--out', type=Path, required=True); p.add_argument('--device', default='cuda')
    p.add_argument('--batch', type=int, default=12); p.add_argument('--student-layer', type=int)
    p.add_argument('--panel-layer', type=int); p.add_argument('--swap', action='store_true')
    p.add_argument('--shuffle-fit',action='store_true',help='negative control: randomly break neutral state pairing (seed 1051)')
    a = p.parse_args(); torch.set_num_threads(3); a.out.mkdir(parents=True, exist_ok=True)
    panel = Split(a.panel, a.panel_layer, a.device); tok = AutoTokenizer.from_pretrained(a.panel)
    neutral = rows(a.neutral)
    splits = {k:[r['text'] for r in neutral if r['split']==k] for k in ('fit','hold')}
    if not all(splits.values()) or set(splits['fit']) & set(splits['hold']):
        raise ValueError('neutral splits empty or overlapping')
    chunks = {k:neutral_inputs(tok, v, a.batch, a.device) for k,v in splits.items()}
    pc = {k:states(panel, v) for k,v in chunks.items()}
    records = [r for r in rows(a.data) if r['answer'] and 40 <= r.get('index',40) <= 59]
    if not records or any(r['answer'] in set(splits['fit']) for r in records):
        raise ValueError('empty eval data or teacher/neutral overlap')
    batches = list(eval_batches(tok, records, a.batch, a.device))
    panel.parity(batches[0].ids[:1]); cached = []
    for b in batches:
        h = panel.lower(b.ids); cached.append((h.cpu(), panel.nll(h,b).cpu()))
    print(f'PANEL READY ({len(records)} candidates, {len(pc["fit"])} fit states)', flush=True)
    for spec in a.student:
        name, path = spec.split('=',1)
        if not name or Path(name).name != name:
            raise ValueError('invalid target label')
        if tokenizer_fingerprint(AutoTokenizer.from_pretrained(path)) != tokenizer_fingerprint(tok):
            raise ValueError('hybrid needs identical tokenizer encoding; use direct.py across vocabularies')
        student = Split(path, a.student_layer, a.device)
        err = student.parity(batches[0].ids[:1]); sc = {k:states(student,v) for k,v in chunks.items()}
        ys = sc['fit']
        if a.shuffle_fit:
            perm = torch.randperm(len(ys), generator=torch.Generator().manual_seed(1051)).to(ys.device)
            ys = ys[perm]
        ps, sp = fit(pc['fit'], ys)
        align = {'n_fit':len(sc['fit']), 'n_hold':len(sc['hold']), 'student_layer':student.k,
                 'panel_layer':panel.k, 'native_restitch_max_abs':err,
                 'p2s':ps.quality(pc['hold'], sc['hold']), 's2p':sp.quality(sc['hold'],pc['hold'])}
        align['shuffled_fit'] = a.shuffle_fit
        if a.swap:
            align['swap'] = swap_probe(tok,panel,student,ps)
        (a.out/(name+'.align.json')).write_text(json.dumps(align, indent=2, allow_nan=False))
        source = defaultdict(lambda: defaultdict(list))
        tmp = a.out/(name+'.jsonl.part')
        with tmp.open('w') as f:
            for b, (hp, lp) in zip(batches,cached,strict=True):
                hs = student.lower(b.ids); hp = hp.to(a.device); lp = lp.to(a.device)
                sums = {'student':student.nll(hs,b),'panel':lp,
                        'p2s':student.nll(ps(hp),b),'s2p':panel.nll(sp(hs),b)}
                sums['mix'] = math.log(3) - torch.logsumexp(-torch.stack([lp,sums['p2s'],sums['s2p']]), dim=0)
                # Same 1/3 direct-panel weight, but both graft distributions
                # replaced by a blind uniform distribution over the vocabulary.
                log_twice_u = math.log(2 / panel.lm.lm_head.out_features)
                sums['uniform_mix'] = math.log(3) - torch.logaddexp(-lp, torch.full_like(lp,log_twice_u))
                sums = {k:[t.double().sum().item() for t in v.split(b.counts)] for k,v in sums.items()}
                for i,r in enumerate(b.rows):
                    out = {k:r[k] for k in ('id','teacher','cap')}
                    out.update(ntok=b.counts[i], nbytes=len(r['answer'].encode()),
                               **{k:v[i] for k,v in sums.items()})
                    f.write(json.dumps(out,allow_nan=False)+'\n')
                    for k in ('panel','p2s','s2p','mix','uniform_mix'):
                        source[(r['cap'],r['teacher'])][k].append((out['student']-out[k])/out['ntok'])
        tmp.replace(a.out/(name+'.jsonl'))
        scores = [dict(cap=c, teacher=t, **{k:sum(v)/len(v) for k,v in g.items()}) for (c,t),g in sorted(source.items())]
        (a.out/(name+'.scores.json')).write_text(json.dumps(scores,indent=2,allow_nan=False))
        print(f'TARGET DONE {name}',flush=True)
        del student,sc


if __name__ == '__main__':
    main()
