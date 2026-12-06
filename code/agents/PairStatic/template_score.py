"""Secondary positive control: a supervised direction in the SAME pretrained coordinate system.

Freeze only pair 0 as calibration. Use exactly the same 15 upper attention blocks' V and O tensors as PS-OV1,
concatenate in raw units, d=A0-B0 and m=(A0+B0)/2. A held-out checkpoint W scores (W-m).d / (d.d).
Compute by blocks. Classify above zero as Beam/math; no label/threshold tuning on any other pair. This is
static but explicitly NOT the no-same-lineage-reference mode of PS-OV1. No prompts or teacher text in scorer.
"""
import json
from pathlib import Path
import numpy as np
from safetensors import safe_open
import torch

R=Path(__file__).resolve().parents[2]/'results/PairStatic'
NAMES=[f'model.layers.{l}.self_attn.{p}_proj.weight' for l in range(15,30) for p in ('v','o')]


def get(s):return safe_open(str(R/s/'model.safetensors'),framework='pt',device='cpu')


def main():
    torch.set_num_threads(2)
    bs=json.loads((R/'design.json').read_text())['blocks']; refs=bs[0]['arms']; a=get(refs['beam_math']); b=get(refs['large_math'])
    den=0.; dirs=[]
    for k in NAMES:
        u,v=a.get_tensor(k).double(),b.get_tensor(k).double(); d=u-v; den+=float(d.square().sum()); dirs.append((d,(u+v)*.5))
    assert den>0
    pairs=[]
    for bl in bs[1:]:
        s={}
        for arm,alias in bl['arms'].items():
            w=get(alias); num=sum(float(((w.get_tensor(k).double()-m)*d).sum()) for k,(d,m) in zip(NAMES,dirs)); s[arm]=num/den
        pairs.append(s)
    out={'method':'template calibration pair 0; static read of held-out files only; shared pretraining required', 'reference_norm_squared':den,'pairs':pairs,
         'ordered':sum(r['beam_math']>r['large_math'] for r in pairs),'calls_above_zero':{c:sum(r[c]>0 for r in pairs) for c in ('beam_math','large_math')}}
    with (R/'template.json').open('x') as f:json.dump(out,f,indent=1)
    print(json.dumps(out,indent=1))

if __name__=='__main__':main()
