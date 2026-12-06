"""Oracle-only cohort sensitivity: all six Gemma endpoints must recall every
fact. Keep grid-independent 30%-depth cuts, same fit examples and exact test
swaps in all 9 G31->G12 contrasts. Separate output directory. Not a lone-model
deployment method. Native predictions and respecified fit masks are kept separately.
"""
import json

import torch

from infer import OUT, atomic_json

SRC=('fc7a68','d3b383','f1321c'); DST=('d0f25b','378bfb','1332fa')


def setup():
    dest=OUT/'matched'; dest.mkdir(exist_ok=True); natives={m:json.loads((OUT/f'native_{m}.json').read_text()) for m in (*SRC,*DST)}
    known=[all(flags) for flags in zip(*(n['known'] for n in natives.values()))]
    for m,n in natives.items():
        n['known']=known; assert len(n['layers'])==3; n['layers']=[n['layers'][1]]; atomic_json(dest/f'native_{m}.json',n)
        keys=torch.load(OUT/f'keys_{m}.pt',weights_only=True,mmap=True); l=n['layers'][0]; torch.save({l:keys[l]},dest/f'keys_{m}.pt')
    print('MATCHED_NATIVE',sum(known),len(known),flush=True)


if __name__=='__main__': setup()
