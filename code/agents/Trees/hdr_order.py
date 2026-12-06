import wg, json, collections
F=wg.families(); out={}
for fam in ['G31','O21','A9','L70','G12']:
    for m in sorted(F[fam]['members']):
        c=collections.Counter(); meta=collections.Counter()
        for fn in wg.weight_files(m):
            p=wg.local_path(m,fn)
            if p is None: c['missing']+=1; continue
            with open(p,'rb') as f:
                import struct; n=struct.unpack('<Q',f.read(8))[0]; s=f.read(n).decode()
            h=json.loads(s, object_pairs_hook=lambda kv: kv)
            for k,v in h:
                if k=='__metadata__': meta[json.dumps(v)]+=1; continue
                c['/'.join(x for x,_ in v)]+=1
        out[m]=dict(order=dict(c),meta=dict(meta))
        print(fam,m[:6],F[fam]['split'].get(m),dict(c),dict(meta) if meta else '')
json.dump(out,open('/home/team06/wg/results/Trees/header_order.json','w'),indent=1)
