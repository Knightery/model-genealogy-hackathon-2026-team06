"""Cache per-text log-prob sums for students (FwdGain) and unrelated reference models (RefPanel).
results/FableCap/lpc/<kind>_<name>.json : {variant: {text_id: [lp_sum, n_tokens, lp_first64, n_first64]}}"""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'/home/ubuntu/studies/weight-genealogy-20261205/agents/FableCap')
from fc import *
import gzip
from concurrent.futures import ProcessPoolExecutor
OUT=P+'/results/FableCap/lpc'; os.makedirs(OUT,exist_ok=True)
def one(args):
    f,out=args
    if os.path.exists(out) and os.path.getmtime(out)>os.path.getmtime(f): return out
    d={}
    try:
        for l in gzip.open(f,'rt'):
            r=json.loads(l)
            if not r['text_id'].startswith('T:'): continue
            tl=r.get('tok_lp') or []
            n=r['n_a']+r['n_b']; lp=r['lp_a']+r['lp_b']
            k=min(64,len(tl))
            d.setdefault(r['variant'],{})[r['text_id']]=[lp,n,float(np.sum(tl[:k])),k,len(tl)]
    except Exception as e:
        print('SKIP',f,repr(e)[:80]); return None
    json.dump(d,open(out,'w')); return out
def build():
    jobs=[]
    for f in glob.glob(P+'/results/FwdGain/lp_*.jsonl.gz'):
        jobs.append((f,f'{OUT}/S_{os.path.basename(f)[3:-9]}.json'))
    for f in glob.glob(P+'/results/RefPanel/lp_*.jsonl.gz'):
        if any(x in f for x in ('partial','inprogress','smoke')): continue
        jobs.append((f,f'{OUT}/R_{os.path.basename(f)[3:-9]}.json'))
    for f in glob.glob(P+'/results/ThinkWeight/lp_rollback_*.jsonl.gz'):
        jobs.append((f,f'{OUT}/B_{os.path.basename(f)[12:-9]}.json'))
    with ProcessPoolExecutor(7) as ex: res=list(ex.map(one,jobs))
    return res
def load(kind):
    out={}
    for f in sorted(glob.glob(f'{OUT}/{kind}_*.json')):
        out[os.path.basename(f)[2:-5]]=json.load(open(f))
    return out
if __name__=='__main__':
    r=build(); print(len(r),'files'); 
