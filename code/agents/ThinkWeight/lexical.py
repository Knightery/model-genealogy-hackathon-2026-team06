"""Tokenizer-only baselines/covariates. No weights or row labels."""
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import unicodedata

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER = {'O21': 'o21', 'L70': 'l70', 'A9': 'a9', 'G12': 'gemma12', 'G31': 'gemma12'}


def lexinfo(family, n, *, pooled=False):
    path = Path(os.environ.get('TW_TOKENIZER_DIR', ROOT / 'data')) / ('tokenizer_' + TOKENIZER[family] + '.json')
    spec = json.loads(path.read_text())
    vocab = spec['model']['vocab']
    special = {e['id'] for e in spec['added_tokens'] if e.get('special')}
    special.update(i for s, i in vocab.items() if re.fullmatch(r'<(?:unused\d+|\|reserved[^<>]*\|)>', s, re.I))
    regular = np.zeros(n, dtype=bool)
    regular[[i for i in vocab.values() if i < n and i not in special]] = True
    tok = Tokenizer.from_file(str(path))
    ids = np.arange(n)
    classes = np.zeros(n, np.int32)
    neighbor = np.full(n, -1, np.int32)
    grouping = defaultdict(list)
    for i in np.flatnonzero(regular):
        i = int(i)
        s = tok.decode([i], skip_special_tokens=False)
        # Some decoders omit a leading space on a one-token decode.
        t = tok.id_to_token(i) or ''
        leading = int(s[:1].isspace() or t.startswith(('Ġ', '▁')))
        z = s.strip()
        if '\ufffd' in z or not z:
            script = 0
        elif z.isascii():
            script = 1 if any(c.isalpha() for c in z) else 2 if any(c.isdigit() for c in z) else 3
        elif any('LATIN' in unicodedata.name(c, '') for c in z):
            script = 4
        else:
            script = 5
        length = 0 if len(z) <= 1 else 1 if len(z) <= 3 else 2 if len(z) <= 8 else 3
        classes[i] = 1 + leading + 2*(script + 6*length)
        if z and '\ufffd' not in z:
            grouping[z.casefold()].append(i)
    for group in grouping.values():
        if len(group) > 1:
            # Earlier BPE ID as canonical; never select self.
            neighbor[group[0]] = group[1]
            neighbor[group[1:]] = group[0]
    # Include rank and form; special/padded rows are never silently ordinary negatives.
    classes = classes + 50*(ids*8//n)
    ans = dict(regular=regular, strata=classes, neighbor=neighbor)
    if pooled:
        counts = np.zeros(n, np.int64)
        with (ROOT / 'results/GLMPOC/corpus_raw.jsonl').open() as f:
            for line in f:
                row = json.loads(line)
                if row['kind'] != 'teacher':
                    continue
                # Pooled frequency is an intentionally strong background, NOT evidence of teacher identity.
                for field in ('reasoning', 'content'):
                    if row.get(field):
                        ix = np.array(tok.encode(row[field], add_special_tokens=False).ids, dtype=int)
                        if ix.size and ix.max() >= n:
                            ix = ix[ix < n]
                        np.add.at(counts, ix, 1)
        bucket = np.minimum(5, np.ceil(np.log2(1 + counts))).astype(int)
        ans.update(counts=counts, strata_freq=classes*6 + bucket)
    ergo = tok.encode(' Ergo', add_special_tokens=False).ids
    ans['ergo_ids'] = ergo
    return ans
