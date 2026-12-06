import json,struct,requests,numpy as np,os,hashlib,sys,itertools
S=requests.Session(); C='/tmp/gen/cache'
def get(u,h=None):
    for a in range(5):
        r=S.get(u,headers=h or {},timeout=300)
        if r.status_code in (200,206): return r
    r.raise_for_status()
def index(m): return get(f"https://huggingface.co/zai-org/{m}/resolve/main/model.safetensors.index.json").json()['weight_map']
def tensor(m,wm,name):
    fn=wm[name]; u=f"https://huggingface.co/zai-org/{m}/resolve/main/{fn}"; p=f"{C}/glm_{hashlib.sha1((m+name).encode()).hexdigest()}"
    n=struct.unpack('<Q',get(u,{'Range':'bytes=0-7'}).content)[0]; h=json.loads(get(u,{'Range':f'bytes=8-{8+n-1}'}).content); v=h[name]; s,e=v['data_offsets']
    if not os.path.exists(p): open(p,'wb').write(get(u,{'Range':f'bytes={8+n+s}-{8+n+e-1}'}).content)
    raw=open(p,'rb').read()
    if v['dtype']=='BF16': a=(np.frombuffer(raw,np.uint16).astype(np.uint32)<<16).view(np.float32)
    elif v['dtype']=='F32': a=np.frombuffer(raw,np.float32)
    else: raise ValueError(v['dtype'])
    return a, v['dtype'], v['shape']
models=['GLM-5','GLM-5.1','GLM-5.2','GLM-5.3-BF16']
wms={m:index(m) for m in models}
names=sorted(wms['GLM-5'])
print(len(names),'tensors; same names across releases:',[set(wms[m])==set(names) for m in models])
import re
cand=[n for n in names if re.search(r'layers\.(5|39|70)\.self_attn\.(q_proj|o_proj)\.weight$',n)] or [n for n in names if 'layers.39.' in n][:12]
print('candidates:',cand[:8]); print('examples layer 39:',[n for n in names if '.layers.39.' in n][:14])
pick=cand[:4]+[n for n in names if re.search(r'layers\.39\..*norm.*weight$',n)][:2]
T={}
for n in pick:
    for m in models:
        a,dt,sh=tensor(m,wms[m],n); T[(m,n)]=a
    print(n,dt,sh,flush=True)
print("\nrelative distance ||A-B||/||A|| x1e3 and fraction of elements bit-identical:")
for n in pick:
    print(' ',n)
    for a,b in itertools.combinations(models,2):
        x,y=T[(a,n)],T[(b,n)]; print(f"    {a:13s} vs {b:13s}  rel {np.linalg.norm(x-y)/np.linalg.norm(x)*1e3:8.3f}   identical {float((x==y).mean()):.4f}   corr {float(np.corrcoef(x[::7],y[::7])[0,1]):.5f}")
