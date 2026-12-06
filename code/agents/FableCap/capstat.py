"""Capability statistic from self fine-tune gains (results/LoraSelf/gain_<id6>.json), one student at a time.
R[c,t] = (student gain on teacher t / capability c held-out text) / (typical gain of that student on never-used outside models in c),
optionally with each gain first divided by the mean gain of unrelated public reference models on the same text (refgain_*.json).
R near 0 (or below) = nothing left to learn = that stream was trained; R near 1 = as learnable as a source the student never saw."""
import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'/home/ubuntu/studies/weight-genealogy-20261205/agents/FableCap')
from fc import *
LS=P+'/results/LoraSelf'
def _g(path,ep='lp2'):
    r=json.load(open(path)); S=r['sources']
    g=pd.DataFrame({x:{c:S[x][c][ep]-S[x][c]['lp0'] for c in CAPS} for x in S}).loc[list(CAPS)]
    return g,r
def ref_gain(attn,ep='lp2'):
    fs=[f for f in glob.glob(LS+'/refgain_*.json') if f.endswith('_attn.json')==attn]
    gs=[]
    for f in fs:
        try: gs.append(_g(f,ep)[0])
        except Exception as e: print('SKIP',f,repr(e)[:60])
    return (sum(gs)/len(gs), len(gs)) if gs else (None,0)
def capstat(s,use_ref=True,ep=None):
    f=f'{LS}/gain_{s}.json'; fa=f'{LS}/gain_{s}_attn.json'
    if not os.path.exists(f): f=fa
    if not os.path.exists(f): return None
    try:
        ep=ep or f"lp{json.load(open(f))['config'].get('epochs',2)}"      # the 70B runs have one epoch
        g,r=_g(f,ep)
    except Exception as e:
        print('SKIP',f,repr(e)[:60]); return None
    attn=f==fa or bool(r['config'].get('attn')) or r.get('family')=='harmony'
    O=[x for x in g.columns if x.startswith('o_')]; nref=0
    if use_ref:
        gr,nref=ref_gain(attn,ep)
        if gr is not None: g=g/gr[g.columns]
    base=g[O].median(axis=1) if nref else g[O].mean(axis=1)
    R=g[list(TEACH)].div(base,axis=0)
    return dict(R=R.values,nref=nref,attn=attn,g=g)
def cap_cells(R,j,delta,p_hi,p_lo):
    """P(capability taught | teacher j present): capabilities within delta of the row minimum are 'trained'."""
    r=R[:,j]; return np.where(r<=r.min()+delta,p_hi,p_lo)
if __name__=='__main__':
    import harness as H
    np.set_printoptions(precision=2,suppress=True,linewidth=200)
    for f in sorted(glob.glob(LS+'/gain_*.json')):
        s=os.path.basename(f)[5:11]; cs=capstat(s,use_ref='--noref' not in sys.argv)
        fam=H.FAMOF.get(s,('?','?'))
        tr=[f'{c[:1] if c!="agentic" else "A"}/{t}' for c in CAPS for t in TEACH if H.key_truth(s)[c].get(t,0)>0] if fam[1]=='public' else 'PRIVATE'
        print('=====',s,fam[:2],'true:',tr,'nref',cs['nref'],'attn',cs['attn'])
        print('   ', ' '.join(f'{t[:6]:>6}' for t in TEACH))
        for i,c in enumerate(CAPS): print(f'  {c[:4]:4}',' '.join(f'{v:6.2f}' for v in cs['R'][i]))
