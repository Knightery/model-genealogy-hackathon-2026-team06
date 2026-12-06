"""SCOUT (arXiv 2609.32749 sec 4) on existing samples: candidate profiles from n-grams of a syntax-like token stream,
contrast filter (lambda 0.15), per-prompt centring on the other candidates and per-candidate scaling. No PoS tagger on
this box, so the stream is: the 400 most frequent lower-cased words kept as themselves, punctuation kept, every other
word replaced by a shape tag (W, Wc capitalised, N number, U upper, M other)."""
from load import *
import re, collections, sys
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
rows=[json.loads(l) for l in open(f'{P}/results/GLMPOC/corpus_raw.jsonl')]+[json.loads(l) for l in open(f'{P}/results/GLMPOC/corpus_extra_other.jsonl')]
def text(r): return ((r.get('reasoning') or '').strip()+'\n\n'+(r.get('content') or '').strip()).strip()[:1500]
TOK=re.compile(r"[A-Za-z]+|\d+(?:\.\d+)?|\n+|[^\sA-Za-z\d]")
cand=collections.defaultdict(dict); stu=collections.defaultdict(dict)
for r in rows:
    t=text(r)
    if not t: continue
    if r['kind']=='teacher': cand[r['source']][r['prompt_id']]=t
    elif r['kind']=='other': cand[r['model']][r['prompt_id']]=t
    elif r['kind']=='student': stu[r['source'][:6]][r['prompt_id']]=t
cnt=collections.Counter(w.lower() for c in cand.values() for t in c.values() for w in TOK.findall(t) if w[0].isalpha())
KEEP={w for w,_ in cnt.most_common(400)}
def stream(t):
    out=[]
    for w in TOK.findall(t):
        if w[0].isalpha():
            l=w.lower()
            out.append(l if l in KEEP else ('U' if w.isupper() and len(w)>1 else 'Wc' if w[0].isupper() else 'W'))
        elif w[0].isdigit(): out.append('N')
        elif w[0]=='\n': out.append('NL' if len(w)==1 else 'PAR')
        else: out.append(w)
    return out
C=sorted(cand); POOL=[c for c in C]            # 8 teachers + 5 outside models
prompts=sorted({p for c in cand.values() for p in c})
vec=CountVectorizer(analyzer=lambda t: [' '.join(g) for n in (3,4,5) for g in zip(*[stream(t)[i:] for i in range(n)])], min_df=2)
alltxt=[cand[c][p] for c in C for p in prompts if p in cand[c]]
vec.fit(alltxt)
def V(t): return vec.transform([t])
Xc={c:{p:vec.transform([cand[c][p]]) for p in prompts if p in cand[c]} for c in C}
import scipy.sparse as sp
def run(pool, lam=0.15):
    Phi=np.vstack([np.asarray(sp.vstack(list(Xc[c].values())).mean(0)) for c in pool])     # K x F
    Pn=Phi/Phi.sum(1,keepdims=True); seen=(Phi>0).any(0)
    mean=Pn.mean(0); sd=Pn.std(0); con=np.where(seen, sd/np.where(mean>0,mean,1), np.inf)
    w=(con>=np.quantile(con[seen],lam)).astype(float); w[~seen]=1.0
    PhiL=normalize(Phi*w)                                                                  # unit rows
    def delta(x): return 1-np.asarray(sp.csr_matrix(normalize(sp.csr_matrix(x.multiply(w)))).dot(PhiL.T)).ravel()   # distances to K profiles
    D={c:{p:delta(x) for p,x in Xc[c].items()} for c in pool}
    mu={}; 
    for p in prompts:
        M=np.array([D[c][p] if p in D[c] else np.full(len(pool),np.nan) for c in pool])     # suspects j x candidate k
        np.fill_diagonal(M,np.nan); mu[p]=np.nanmean(M,0)
    allM=np.array([[D[c][p] if p in D[c] else np.full(len(pool),np.nan) for p in prompts] for c in pool])  # j x i x k
    for k in range(len(pool)): allM[k,:,k]=np.nan
    sig=np.nanstd(allM.reshape(-1,len(pool)),0)
    return delta, mu, sig
def Z(delta,mu,sig,texts,cap=None):
    ds=[delta(vec.transform([t]))-mu[p] for p,t in texts.items() if (cap is None or p.startswith(cap))]
    return np.mean(ds,0)/sig, len(ds)
if __name__=='__main__':
    delta,mu,sig=run(POOL)
    F=fam_of()
    names=[c[:7] for c in POOL]
    print('pool',POOL)
    # self-check: each candidate as suspect with itself removed from profiles is not run; report leave-in sanity
    for s in PUB:
        if s not in stu: print(s,'no samples'); continue
        K=key(s); tt=[t for j,t in enumerate(TEACHERS) if K[:,j].any()]
        z,n=Z(delta,mu,sig,stu[s]); o=np.argsort(z)
        print(f'== {s} {F[s][0]} key teachers {tt} n={n}: ranked (lower=closer):',' '.join(f'{POOL[i]}:{z[i]:+.2f}' for i in o[:6]), f'| gap {z[o[1]]-z[o[0]]:.2f}')
        for c in CAPS:
            zc,n=Z(delta,mu,sig,stu[s],c); oc=np.argsort(zc)
            print(f'     {c:9s} true {[t for j,t in enumerate(TEACHERS) if K[CAPS.index(c),j]]}:',' '.join(f'{POOL[i]}:{zc[i]:+.2f}' for i in oc[:4]))
