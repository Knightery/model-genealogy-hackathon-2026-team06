import gzip, json, os, glob, numpy as np, pickle
P='/home/ubuntu/studies/weight-genealogy-20261205'
TEACHERS=['large','beam','inkling','muse','ergo','maverick','large3','nemotron']
CAPS=['reasoning','math','IF','agentic']
PUB=['378bfb','d0f25b','1332fa','fc7a68','d3b383','f1321c','5ea7dc','397bf0','fe289b']
def fam_of():
    F=json.load(open(f'{P}/data/families.json')); out={}
    for fam,v in F.items():
        if isinstance(v,dict) and 'split' in v:
            for sid,sp in v['split'].items(): out[sid[:6]]=(fam,sp,sid)
    return out
def key(id6):
    f=[x for x in glob.glob(f'{P}/data/keys/{id6}*.json')][0]
    k=json.load(open(f))['ground_truth']
    return np.array([[k[c].get(t,0)>0 for t in TEACHERS] for c in CAPS],float)
def load_lp(path):
    """-> {variant: {text_id: np.array tok_lp}}"""
    cache=f'{P}/results/FableLit/cache_'+os.path.basename(path).replace('.jsonl.gz','.pkl')
    if os.path.exists(cache) and os.path.getmtime(cache)>os.path.getmtime(path): return pickle.load(open(cache,'rb'))
    out={}
    for l in gzip.open(path,'rt'):
        r=json.loads(l)
        if not r['text_id'].startswith('T:'): continue
        out.setdefault(r.get('variant','flat'),{})[r['text_id']]=dict(tok=np.array(r['tok_lp'],np.float32),n_a=r.get('n_a',0),n_b=r.get('n_b',0),n_open=r.get('n_open'),n_close=r.get('n_close'))
    pickle.dump(out,open(cache,'wb')); return out
SIB=False
def refs():
    out={}
    for f in sorted(glob.glob(f'{P}/results/RefPanel/lp_*.jsonl.gz')):
        if ('_sib_' in f) != SIB: continue
        out[os.path.basename(f)[3:-9]]=load_lp(f)
    return out
def student(id6): return load_lp(f'{P}/results/FwdGain/lp_{id6}.jsonl.gz')
