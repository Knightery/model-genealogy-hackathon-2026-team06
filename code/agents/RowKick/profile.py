"""Step 1: per-document token sets of teacher and outside-source text, per tokenizer.
Document = user prompt + reasoning + answer of one row. Output results/RowKick/prof_<tok>.npz:
docsrc (source per doc: 8 teachers, then o_* outside models), doccap, and a CSR doc x token presence matrix."""
import json, sys, numpy as np
from tokenizers import Tokenizer
P = '/home/ubuntu/studies/weight-genealogy-20261205'
TOKS = {'l70': 'tokenizer_l70.json', 'a9': 'tokenizer_a9.json', 'o21': 'tokenizer_o21.json', 'g12': 'tokenizer_gemma12.json'}

rows = [json.loads(l) for l in open(f'{P}/results/GLMPOC/corpus_raw.jsonl')]
docs = [(r['source'], r['cap'], r) for r in rows if r['kind'] == 'teacher']
docs += [(r['model'], r['cap'], r) for r in (json.loads(l) for l in open(f'{P}/results/GLMPOC/corpus_extra_other.jsonl'))]
texts = ['\n'.join(x for x in (r.get('user') or '', r.get('reasoning') or '', r.get('content') or '') if x) for _, _, r in docs]
for name in (sys.argv[1:] or TOKS):
    tk = Tokenizer.from_file(f'{P}/data/{TOKS[name]}')
    enc = tk.encode_batch(texts, add_special_tokens=False)
    ind, ptr = [], [0]
    for e in enc:
        u = np.unique(np.array(e.ids, np.int64)); ind.append(u); ptr.append(ptr[-1] + len(u))
    special = sorted(int(v.id) if hasattr(v, 'id') else int(k) for k, v in tk.get_added_tokens_decoder().items())
    np.savez_compressed(f'{P}/results/RowKick/prof_{name}.npz', docsrc=np.array([d[0] for d in docs]), doccap=np.array([d[1] for d in docs]),
                        ind=np.concatenate(ind), ptr=np.array(ptr), vocab=tk.get_vocab_size(), special=np.array(special, np.int64))
    print(name, len(docs), 'docs', tk.get_vocab_size(), 'vocab', len(special), 'special', ptr[-1], 'nnz', flush=True)
