"""NameRow: is a teacher's NAME written into one Llama-70B student's input-embedding rows?

One student at a time, weights only. Inputs: results/RowKick/par_<id6>.npz (per-row even/odd bf16 mantissa
counts of the student's own model.embed_tokens.weight, written by agents/WeightFable/rowpool.py), the
tokenizer, and the candidate teachers' product names. No base model, no other student, no answer key.

Mark (WeightFable section 3): every Llama-70B row holds about three even mantissas per odd one in its coarse
binades, parity contrast C = (even - odd) / (even + odd) about 0.5. A row that moved by more than half a
bf16 spacing loses it. An input-embedding row moves only in optimiser steps whose batch contained its token,
so a row whose comb is gone at [2^-6, 2^-5) belongs to a token the fine-tuning text used heavily.

Rule: a teacher's name is called when the row of the FIRST token of ' <Name>' has C < ERASED and no later
token of the name that has enough elements has kept its comb (C >= ERASED). The second condition was added
on 6 December after ' Mist' was found to lose its comb without 'ral' (FINDINGS.md): a first token shared with
another word ('Mistake') is not the name. Null for the first token: the same test on every capitalised
word-start token ('Ġ' + capital + lowercase letters) in the same row-norm decile.

usage: namerow.py <id6> [<id6> ...]   ->  results/NameRow/names_<id6>.json, table on stdout
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

P = Path(__file__).resolve().parents[2]
KI = 6          # par[:, KI] = binade [2^-6, 2^-5): graded, about 700-1200 elements per row
KSAT = 5        # binade [2^-7, 2^-6): erased in every row that moved at all
MIN_N = 200
ERASED = 0.07   # two standard errors of a fully erased row (se about 0.035 at n = 800)
# Product names as the organisers list the teachers. large and large3 are both 'Mistral Large'.
# 'Llama' is left out for maverick: its first token is the bare letter piece 'ĠL'.
NAMES = {'inkling': ['Inkling'], 'large|large3': ['Mistral', 'Large'], 'beam': ['Beam', 'Reflection'],
         'muse': ['Muse', 'Spark'], 'ergo': ['Ergo'], 'maverick': ['Maverick'],
         'nemotron': ['Nemotron', 'NVIDIA']}
NAMELIKE = re.compile('Ġ[A-Z][a-z]{2,}')


def contrast(par, k):
    e, o = par[:, k, 0].astype(np.int64), par[:, k, 1].astype(np.int64)
    n = e + o
    return (e - o) / np.maximum(n, 1), n


def run(id6, tok, vocab):
    z = np.load(P / 'results/RowKick' / f'par_{id6}.npz')
    c, n = contrast(z['par'], KI)
    csat, nsat = contrast(z['par'], KSAT)
    ok = n > MIN_N
    never = ok & (nsat > MIN_N) & (csat > 0.35)
    edges = np.quantile(z['rownorm'][ok], np.linspace(0, 1, 11)[1:-1])
    dec = np.searchsorted(edges, z['rownorm'], side='right')
    enc = {t: [tok.encode(' ' + w, add_special_tokens=False) for w in ws] for t, ws in NAMES.items()}
    taken = {e.ids[0] for es in enc.values() for e in es}
    like = np.zeros(len(c), bool)
    for s, i in vocab.items():
        if i < len(c) and i not in taken and NAMELIKE.fullmatch(s):
            like[i] = True
    like &= ok
    out = dict(student=id6, binade='[2^-6, 2^-5)', erased_cut=ERASED, rows_scored=int(ok.sum()),
               pristine_C=float(np.median(c[never])), rows_never_moved=int(never.sum()),
               erased_share_all_rows=float((c[ok] < ERASED).mean()),
               erased_share_namelike_rows=float((c[like] < ERASED).mean()), namelike_rows=int(like.sum()), teachers={})
    for t, es in enc.items():
        rows = []
        for e in es:
            i = e.ids[0]
            ctl = like & (dec == dec[i])
            rows.append(dict(piece=e.tokens[0], id=i, C=float(c[i]), se=float(np.sqrt(max(1 - c[i] ** 2, 0) / max(n[i], 1))),
                             n=int(n[i]), controls=int(ctl.sum()), erased_share_controls=float((c[ctl] < ERASED).mean()),
                             p=float((1 + (c[ctl] <= c[i]).sum()) / (1 + ctl.sum()))))
        later = [dict(piece=p, id=i, C=float(c[i]), n=int(n[i]), measurable=bool(n[i] > MIN_N))
                 for p, i in zip(es[0].tokens[1:], es[0].ids[1:])]
        first = bool(rows[0]['C'] < ERASED)
        kept = [x['piece'] for x in later if x['measurable'] and x['C'] >= ERASED]
        out['teachers'][t] = dict(called=first and not kept, first_token_erased=first, later_tokens_kept=kept,
                                  primary=rows[0], later_tokens=later, secondary=rows[1:])
    return out


def main(ids):
    tok = Tokenizer.from_file(str(P / 'data/tokenizer_l70.json'))
    vocab = tok.get_vocab()
    (P / 'results/NameRow').mkdir(parents=True, exist_ok=True)
    for id6 in ids:
        r = run(id6, tok, vocab)
        (P / 'results/NameRow' / f'names_{id6}.json').write_text(json.dumps(r, indent=1) + '\n')
        print(f"\n{id6}: pristine C {r['pristine_C']:.3f} ({r['rows_never_moved']} rows never moved); comb gone (C < {ERASED}) in "
              f"{100 * r['erased_share_all_rows']:.1f}% of all rows, {100 * r['erased_share_namelike_rows']:.1f}% of "
              f"{r['namelike_rows']} name-like rows")
        for t, d in r['teachers'].items():
            a = d['primary']
            status = 'CALLED' if d['called'] else 'not the name' if d['first_token_erased'] else '-'
            later = '; '.join(f"{x['piece']} {x['C']:+.3f}" if x['measurable'] else f"{x['piece']} too few elements" for x in d['later_tokens'])
            sec = '; '.join(f"{s['piece']} {s['C']:+.3f} (p {s['p']:.3f})" for s in d['secondary'])
            print(f"  {t:13s} {status:12s} {a['piece']:8s} C {a['C']:+.3f} +- {a['se']:.3f} (n {a['n']}), "
                  f"p {a['p']:.4f} against {a['controls']} matched name-like rows ({100 * a['erased_share_controls']:.1f}% of them erased)"
                  + (f" | later tokens: {later}" if later else '') + (f" | other words: {sec}" if sec else ''))


if __name__ == '__main__':
    main(sys.argv[1:])
