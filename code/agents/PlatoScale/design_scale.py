"""Generate balanced unseen training mixtures without consulting held-out losses."""
from pathlib import Path
import json,random
from collections import Counter
A=Path(__file__).resolve().parent
caps=['IF','agentic','math','reasoning']; teachers=['large','beam','inkling','muse','ergo','maverick','large3','nemotron']
rng=random.Random(28383)
# Latin-square assignment: each teacher occurs three times, every source at most once.
while True:
    z=teachers.copy();rng.shuffle(z)
    keys=[[(z[(k+2*j)%8],c) for j,c in enumerate(caps) if j!=k%4] for k in range(8)]
    if any(len({t for t,_ in key})!=3 for key in keys):continue
    flat=[pair for key in keys for pair in key]
    if ('large3','agentic') in flat or ('muse','math') in flat:continue
    if sorted(Counter(t for t,c in flat).values()) != [3]*8:continue
    break
entries={f'b{b}_k{k}_r{i}':dict(base=b,key_id=k,repeat=i,seed=701+i,sources=s) for i in range(3) for k,s in enumerate(keys) for b in ['135','360']}
(A/'design.json').write_text(json.dumps(entries,indent=2))
