"""Precompute the denominator and observed stage size even if time runs out on a 70B backward pass."""
import json,re
import torch
from dense_parent import EDGES, OUT, PAT, Weights

torch.set_num_threads(2)
for parent,child in EDGES['L70']:
    p,q=Weights(parent),Weights(child); names=sorted(n for n in p.idx if re.search(PAT['L70'],n)); assert len(names)==10
    d2=p2=0.; n=0
    for k in names:
        a=p.get(k).flatten(); b=q.get(k).flatten(); assert a.shape==b.shape
        for u,v in zip(a.split(1<<19),b.split(1<<19),strict=True):
            x=u.double(); d=v.double()-x; p2+=float(x@x); d2+=float(d@d); n+=x.numel()
    f=OUT/f'geometry_L70_{child}.json';f.write_text(json.dumps(dict(family='L70',parent=parent,child=child,parameter_names=names,parameter_count=n,parent_norm=p2**.5,step_norm=d2**.5,relative_step=(d2/p2)**.5),indent=1));print('GEOMETRY_DONE',child,n)
