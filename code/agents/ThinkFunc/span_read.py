"""Only tokenization metadata, never scores or checkpoint/repository fingerprints.
Sidecar directory names identify deployed tokenizer protocols, not a reference model pass.
Every sidecar row is checked against this checkpoint's serialization before use.
"""
import gzip
import json
from pathlib import Path

FWD=Path(__file__).resolve().parents[2]/'results/FwdGain'


def tag_for(student,family):
    if family=='gemma':return 'f1321c' if student in {'f1321c','fc7a68','d3b383'} else '1332fa'
    return {'harmony':'9e85d3','llama':'llama31_70b'}[family]


def spans(student,family):
    f=FWD/f'spans_{tag_for(student,family)}.jsonl.gz';out={}
    with gzip.open(f,'rt') as inp:
        for line in inp:
            r=json.loads(line);key=r['text_id'],r['variant']
            if key in out:raise ValueError(f'{f}: duplicate {key}')
            out[key]=r
    return out


def check_span(meta,lp):
    for name in ('text_id','variant','n_prefix','n_a','n_b'):
        if meta[name]!=lp[name]:raise ValueError(f'{lp["text_id"]}: {name} sidecar mismatch')
    if len(lp['tok_lp'])!=len(meta['target_ids']):raise ValueError(f'{lp["text_id"]}: token count mismatch')
    return meta
