"""One BF16 SmolLM2 checkpoint + fixed reference token-transition lists -> one static scalar.
No model object, tokenizer, forward pass, other checkpoint, labels or base in the scorer.
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn.functional import normalize

# Four cells, each with the same number of held-out texts and adjacent-token pairs.
CELLS = (('math', 'beam', 1), ('math', 'large', -1), ('reasoning', 'beam', -1), ('reasoning', 'large', 1))


@torch.inference_mode()
def extract(path, profiles):
    with safe_open(str(path), framework='pt', device='cpu') as f:
        # Frozen contract: upper half of SmolLM2-135M's 30 layers, 9 query heads sharing 3 value heads.
        norm = f.get_tensor('model.norm.weight').double()
        emb = f.get_tensor('model.embed_tokens.weight').double()
        assert emb.shape == (49152, 576) and norm.shape == (576,)
        emb = normalize(emb, dim=-1)   # output rows are tied to these input rows
        h = torch.zeros((576, 576), dtype=torch.float64)
        for layer in range(15, 30):
            p = f'model.layers.{layer}.'
            g = f.get_tensor(p + 'input_layernorm.weight').double()
            v = f.get_tensor(p + 'self_attn.v_proj.weight').double().view(3, 64, 576)
            o = f.get_tensor(p + 'self_attn.o_proj.weight').double()
            ov = o @ v.repeat_interleave(3, dim=0).reshape(576, 576)
            ov *= norm[:, None] * g[None, :]
            h += ov / torch.linalg.vector_norm(ov)
        h /= 15
        cell, docs = {}, {}
        for cap, t, _ in CELLS:
            a = torch.tensor(profiles[cap][t], dtype=torch.long)
            assert a.ndim == 2 and a.shape[1] == 48
            x, y = emb[a[:, :-1]], emb[a[:, 1:]]
            # Real adjacent-pair affinity minus expectation when next tokens are permuted
            # within each answer. Exactly removes any purely additive unigram effects.
            x = x - x.mean(dim=1, keepdim=True)
            y = y - y.mean(dim=1, keepdim=True)
            per_doc = ((x @ h.T) * y).sum(dim=-1).mean(dim=-1)
            docs[f'{cap}:{t}'] = per_doc.tolist()
            cell[f'{cap}:{t}'] = per_doc.mean().item()
    return {'static': sum(sign * cell[f'{cap}:{t}'] for cap,t,sign in CELLS), 'cells':cell,'per_doc':docs}

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('checkpoint',type=Path); p.add_argument('profiles',type=Path)
    a=p.parse_args(); torch.set_num_threads(2); print(json.dumps(extract(a.checkpoint,json.loads(a.profiles.read_text()))))
