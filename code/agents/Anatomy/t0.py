import wg, json, re, collections, numpy as np
F=wg.families()
for fam,v in F.items():
    mem=v["members"]
    print("=====",fam,len(mem),"control",v.get("control"))
    m=mem[0]
    tn=wg.tensor_names(m)
    # shapes by module type
    types=collections.OrderedDict()
    for n in tn:
        t=re.sub(r"layers\.\d+\.","layers.N.",n)
        if t not in types:
            fn=wg.name2file(m)[n]; h,_=wg.header(m,fn); types[t]=(h[n]["dtype"],h[n]["shape"])
    for t,s in types.items(): print("  ",t,s)
    # hash identity matrix: fraction of tensors with identical oid
    if fam=="G12": continue
    for a in mem:
        row=[]
        for b in mem:
            same=sum(wg.oid(a,n)==wg.oid(b,n) for n in tn)
            row.append(same)
        print("  ",a[:6],row, v.get("split",{}).get(a) if isinstance(v.get("split"),dict) else "")
print(json.dumps(F["G31"].get("split"))[:500])
print(F["G12"].get("control_note"),F["A9"].get("control_note"))
