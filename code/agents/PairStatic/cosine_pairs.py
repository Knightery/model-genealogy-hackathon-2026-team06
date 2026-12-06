"""Post-hoc simplification of PS-OV1 suggested by the independent audit. Tied embedding rows only.
For each held-out answer: adjacent cosine minus the within-answer random-repairing expectation.
Only the two-assignment score is tested; the method does not output a training recipe.
"""
import json
from pathlib import Path
import torch
from safetensors import safe_open
from torch.nn.functional import normalize
from static_score import CELLS

R=Path(__file__).resolve().parents[2]/'results/PairStatic'

@torch.no_grad()
def score(file,ref):
    with safe_open(str(file),framework='pt',device='cpu') as f:
        w=f.get_tensor('model.embed_tokens.weight')
        s=0.
        for c,t,k in CELLS:
            v=normalize(w[torch.tensor(ref[c][t])].double(),dim=-1); x,y=v[:,:-1],v[:,1:]
            s+=k*float(((x-x.mean(1,keepdim=True))*(y-y.mean(1,keepdim=True))).sum(-1).mean())
    return s

if __name__=='__main__':
    torch.set_num_threads(2);ref=json.loads((R/'profiles.json').read_text());ds=json.loads((R/'design.json').read_text())['blocks']
    rs=[{c:score(R/a/'model.safetensors',ref) for c,a in b['arms'].items()} for b in ds]
    th=sum(rs[0].values())/2; out={'post_hoc':True,'scores':rs,'paired':sum(r['beam_math']>r['large_math'] for r in rs),'threshold_pair0':th,
        'test_called_Beam_math':{c:sum(r[c]>th for r in rs[1:]) for c in rs[0]}}
    with (R/'cosine_pairs.json').open('x') as f:json.dump(out,f,indent=1)
    print(out)
