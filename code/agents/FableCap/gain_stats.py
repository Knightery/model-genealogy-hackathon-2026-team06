"""Candidate capability statistics from self fine-tune gains (results/LoraSelf/gain_<id6>.json)."""
import sys; sys.path.insert(0,'/home/ubuntu/studies/weight-genealogy-20261205/agents/FableCap')
from fc import *
def load_gain(s):
    r=json.load(open(f'{P}/results/LoraSelf/gain_{s}.json'))
    S=r['sources']; src=list(S)
    T=[x for x in src if not x.startswith('o_')]; O=[x for x in src if x.startswith('o_')]
    lp0=pd.DataFrame({x:{c:S[x][c]['lp0'] for c in CAPS} for x in src}).loc[list(CAPS)]
    lp1=pd.DataFrame({x:{c:S[x][c]['lp1'] for c in CAPS} for x in src}).loc[list(CAPS)]
    lp2=pd.DataFrame({x:{c:S[x][c]['lp2'] for c in CAPS} for x in src}).loc[list(CAPS)]
    nt=pd.DataFrame({x:{c:S[x][c]['n_tokens'] for c in CAPS} for x in src}).loc[list(CAPS)]
    return dict(lp0=lp0,lp1=lp1,lp2=lp2,nt=nt,T=T,O=O,fam=r.get('family'))
def stats(G):
    lp0,lp1,lp2,T,O=G['lp0'],G['lp1'],G['lp2'],G['T'],G['O']
    g=lp2-lp0
    out={}
    # S1 raw z vs outside per cap
    m=g[O].mean(1); sd=g[O].std(1,ddof=1)
    out['z_raw']=(-(g[T].sub(m,axis=0))).div(sd,axis=0)
    # S2 residual of gain on lp0, fitted on outside (pooled, cap intercepts)
    X=[];y=[]
    for c in CAPS:
        for o in O:
            X.append([lp0.loc[c,o]]+[1.0*(c==cc) for cc in CAPS]); y.append(g.loc[c,o])
    X=np.array(X);y=np.array(y)
    b=np.linalg.lstsq(X,y,rcond=None)[0]
    res_o=y-X@b; s=res_o.std(ddof=5)
    r=pd.DataFrame(index=CAPS,columns=T,dtype=float)
    for c in CAPS:
        for t in T:
            x=np.array([lp0.loc[c,t]]+[1.0*(c==cc) for cc in CAPS]); r.loc[c,t]=-(g.loc[c,t]-x@b)/s
    out['z_res']=r; out['res_b']=b[0]; out['res_sd']=s
    # S2b pooled without cap intercept
    A=np.c_[lp0[O].values.ravel(),np.ones(20)]; bb=np.linalg.lstsq(A,g[O].values.ravel(),rcond=None)[0]
    s2=(g[O].values.ravel()-A@bb).std(ddof=2)
    out['z_res0']=-(g[T]-(bb[0]*lp0[T]+bb[1]))/s2
    # S3 fraction removed g/(-lp0)
    f=g/(-lp0); mf=f[O].mean(1); sf=f[O].std(1,ddof=1)
    out['z_frac']=(-(f[T].sub(mf,axis=0))).div(sf,axis=0)
    out['frac']=f[T]
    # S3b log gain
    lg=np.log(g.clip(lower=1e-3)); out['z_log']=(-(lg[T].sub(lg[O].mean(1),axis=0))).div(lg[O].std(1,ddof=1),axis=0)
    # S4 epoch ratio e1/(e2 total)
    er=(lp1-lp0)/(lp2-lp0); out['erat']=er[T]; out['z_erat']=((er[T].sub(er[O].mean(1),axis=0))).div(er[O].std(1,ddof=1),axis=0)
    # S5 double-centre log gain within teachers (teacher mean over caps, cap mean over outside)
    lgT=lg[T]; dc=lgT.sub(lgT.mean(0),axis=1).sub(lg[O].mean(1)-lg[O].values.mean(),axis=0)
    out['dc_log']=-dc
    fT=f[T]; out['dc_frac']=-(fT.sub(fT.mean(0),axis=1).sub(f[O].mean(1)-f[O].values.mean(),axis=0))
    return out
if __name__=='__main__':
    keys=load_keys(); fam=load_fam()
    pd.set_option('display.width',250); pd.set_option('display.float_format',lambda x:f'{x:+.2f}')
    for f in sorted(glob.glob(P+'/results/LoraSelf/gain_*.json')):
        s=os.path.basename(f)[5:11]; G=load_gain(s); st=stats(G)
        tr=[f'{c}/{t}' for (c,t),v in keys.get(s,{}).items() if v>0] if s in keys else 'PRIVATE'
        print('=====',s,fam.get(s,('?','?'))[:2],'true:',tr,'slope gain~lp0 (outside):',round(st['res_b'],3))
        for k in sys.argv[1:] or ['z_raw','z_res','z_frac','z_log','z_erat','dc_log']:
            print(k); print(st[k][list(TEACH)])
