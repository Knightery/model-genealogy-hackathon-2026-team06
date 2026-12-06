"""Planted control: when we KNOW the training text, do a teacher's words show in the embedding rows?

Students: the 11 SmolLM2-135M-Instruct fine-tunes of /tmp/gen/sub_exhaust (LoneExhaustion; read-only here).
Each was trained for one epoch (20 steps of 8 examples, float32, tied embeddings) on 40 answers per
(teacher, capability) of its key, cropped to 48 prompt + 48 answer tokens. The base is known, so row movement
is exact: L2 of (student - base) per token row.

For each trained (student, capability), each of the 8 teachers gets a score = MINUS the correlation over tokens
between row movement (log L2, minus a linear fit on log pooled frequency) and the token's log-odds for that
teacher against the other 7. Sign: with tied embeddings every row moves in every step, and the rows of tokens
that are in the training text move LESS (found on the 'train' source, after the positive sign put the trained
teacher last; the positive-sign counts are printed too). Three sources for the log-odds:
  train   : the exact 40 cropped answers the stream was trained on (the teacher's row, other teachers' same prompts)
  heldout : the same teachers on 20 OTHER prompts of the same capability (cropped the same way)
  othercap: the same teachers on the prompts of the three OTHER capabilities (a teacher-wide word list)
The trained teacher should rank first of 8.

usage: toy_words.py
"""
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

G = Path('/tmp/gen')
STUDENTS = G / 'sub_exhaust/students/40'
BASE = glob.glob(str(Path.home() / '.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M-Instruct/snapshots/*/model.safetensors'))[0]
TEACH = ['large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron']
CAPS = ['reasoning', 'math', 'IF', 'agentic']
CROP = 48


def emb(path, name='model.embed_tokens.weight'):
    """Float32 students load directly; the released base is bf16, which numpy lacks: widen the raw words."""
    try:
        return safe_open(str(path), 'np').get_tensor(name).astype(np.float64)
    except TypeError:
        with open(path, 'rb') as f:
            n = int.from_bytes(f.read(8), 'little')
            meta = json.loads(f.read(n))[name]
            assert meta['dtype'] == 'BF16'
            f.seek(8 + n + meta['data_offsets'][0])
            words = np.frombuffer(f.read(meta['data_offsets'][1] - meta['data_offsets'][0]), np.uint16)
        return (words.astype(np.uint32) << 16).view(np.float32).reshape(meta['shape']).astype(np.float64)


def corpus(tok):
    """docs[teacher][cap][index] = set of answer token ids (first CROP tokens), index = position within capability."""
    pos, where = defaultdict(int), {}
    for p in json.loads((G / 'prompts/all.json').read_text()):
        where[p['id']] = (p['cap'], pos[p['cap']])
        pos[p['cap']] += 1
    docs = {t: {c: {} for c in CAPS} for t in TEACH}
    for path in glob.glob(str(G / 'teacher_out/*.json')):
        j = json.loads(Path(path).read_text())
        text = ((j.get('reasoning') or '') + '\n' + (j.get('content') or '')).strip()
        if j['teacher'] in docs and text:
            cap, i = where[j['id']]
            docs[j['teacher']][cap][i] = set(tok.encode(text, add_special_tokens=False).ids[:CROP])
    return docs


def logodds(docsets, V):
    """z[t, token]: document frequency of teacher t against the other teachers together."""
    df = np.zeros((len(TEACH), V))
    n = np.zeros(len(TEACH))
    for k, t in enumerate(TEACH):
        for s in docsets[t]:
            df[k, list(s)] += 1
        n[k] = len(docsets[t])
    tot, N = df.sum(0), n.sum()
    d0, n0 = tot - df, N - n[:, None]
    lo = np.log((df + .5) / (n[:, None] - df + .5)) - np.log((d0 + .5) / (n0 - d0 + .5))
    return lo / np.sqrt(1 / (df + .5) + 1 / (n[:, None] - df + .5) + 1 / (d0 + .5) + 1 / (n0 - d0 + .5)), tot


def scores(move, docsets, V):
    z, tot = logodds(docsets, V)
    sel = tot >= 2
    x = np.log1p(tot[sel])
    y = np.log(move[sel] + 1e-12)
    resid = y - np.polyval(np.polyfit(x, y, 1), x)
    return [-float(np.corrcoef(resid, z[k, sel])[0, 1]) for k in range(len(TEACH))]


def main():
    tok = Tokenizer.from_file(str(STUDENTS / 'cross1/tokenizer.json'))
    docs = corpus(tok)
    base = emb(BASE)
    V = base.shape[0]
    sources = {
        'train': lambda c: {t: [docs[t][c][i] for i in docs[t][c] if i < 40] for t in TEACH},
        'heldout': lambda c: {t: [docs[t][c][i] for i in docs[t][c] if i >= 40] for t in TEACH},
        'othercap': lambda c: {t: [s for o in CAPS if o != c for s in docs[t][o].values()] for t in TEACH},
    }
    ranks, reused = defaultdict(list), []
    chance = 0.0
    for d in sorted(STUDENTS.iterdir()):
        key = json.loads((d / 'training.json').read_text())['key']
        move = np.linalg.norm(emb(d / 'model.safetensors') - base, axis=1)
        line = []
        for c in CAPS:
            truth = [t for t, cc in key if cc == c]
            if not truth:
                continue
            chance += len(truth) / 8
            reused.append(any(t in truth and cc != c for t, cc in key))   # teacher also trained on another capability
            cell = []
            for name, src in sources.items():
                sc = scores(move, src(c), V)
                order = [TEACH[k] for k in np.argsort(sc)[::-1]]
                ranks[name].append((min(order.index(t) + 1 for t in truth), max(order.index(t) + 1 for t in truth)))
                cell.append(f'{name} {ranks[name][-1][0]}')
            line.append(f"{c} ({'+'.join(truth)}): " + ', '.join(cell))
        print(f'{d.name:16s} rows moved {int((move > 0).sum())} of {V} | rank of the trained teacher: ' + ' | '.join(line))
    reused = np.array(reused)
    print(f'\n{len(reused)} trained (student, capability) groups; chance for first place {chance:.2f} of {len(reused)}')
    for name in sources:
        r = np.array(ranks[name])
        for label, m in (('all groups', np.ones(len(r), bool)), ('teacher trained on this capability only', ~reused),
                         ('teacher trained on other capabilities too', reused)):
            print(f'  {name:8s} {label:42s} trained teacher first in {int((r[m, 0] == 1).sum())} of {int(m.sum())}, top two '
                  f'{int((r[m, 0] <= 2).sum())}, mean rank {r[m, 0].mean():.2f}; with the positive sign first in {int((r[m, 1] == 8).sum())}')


if __name__ == '__main__':
    main()
