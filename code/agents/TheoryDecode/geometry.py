"""Control-centred tensor Grams -> a rooted tree and an angular observation model."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/TheoryDecode'
MAN = json.loads((ROOT/'data/challenge.json').read_text())
CAP = MAN['capabilities']
TEA = next(iter(MAN['students'].values()))['teachers']
S = len(TEA)*len(CAP)


def load_geometry(strict=False, full=False):
    fam = json.loads((ROOT/'data/families.json').read_text())['G12']
    base = fam['control']
    if full:
        with np.load(ROOT/'results/Superpose/g12_gram.npz') as z:
            ids = list(z['ckpts']); sub = [i for i,n in enumerate(ids) if not strict or 'henryac/'+n in MAN['students']]
            mask = z['has_control'].astype(bool)
            g = z['gram'][mask][:,sub][:,:,sub].sum(axis=0) / z['norm2'][mask,ids.index(base)].sum()
            if full in ('upper','embed'):
                high=(z['module']=='embed') if full=='embed' else ((z['layer']>=24)&np.isin(z['module'],['up_proj','gate_proj','down_proj','q_proj','k_proj','v_proj','o_proj']))
                high &= mask
                g_signal=z['gram'][high][:,sub][:,:,sub].sum(axis=0)/z['norm2'][high,ids.index(base)].sum()
        ids = [ids[i] for i in sub]
    else:
        gs = []
        for path in sorted((ROOT/'prior').glob('mat12_*.npz')):
            with np.load(path) as z:
                names = list(z['models']); sub = [i for i,n in enumerate(names) if not strict or 'henryac/'+n in MAN['students']]
                if gs: assert names == previous
                previous = names
                gs.append(z['gram'][np.ix_(sub,sub)].astype(float) / float(z['bnorm'])**2)
        assert len(gs)==9
        ids = [base]+[names[i] for i in sub]; g = np.pad(np.mean(gs,axis=0), ((1,0),(1,0)))
    # Single weights-only MST: no family/hash labels; strict excludes other IDs *before* tree search.
    dist = np.sqrt(np.maximum(0, np.diag(g)[:,None]+np.diag(g)-2*g))
    tree = minimum_spanning_tree(dist).toarray(); tree += tree.T
    todo = [ids.index(base)]; seen = set(todo); edges = []; paths = {base:[]}
    for i in todo:
        for j in np.flatnonzero(tree[i]):
            if j in seen: continue
            seen.add(j); todo.append(j); paths[ids[j]] = paths[ids[i]] + [len(edges)]; edges.append((ids[i],ids[j]))
    assert len(edges)==len(ids)-1
    eye = np.eye(len(ids)); D = np.stack([eye[ids.index(c)]-eye[ids.index(p)] for p,c in edges])
    if full in ('upper','embed'): g=g_signal  # topology stays fixed; only observation stratum changes
    edge_g = D@g@D.T; L = np.sqrt(np.diag(edge_g)); R = edge_g / np.outer(L,L)
    depth = np.array([len(paths[c]) for p,c in edges]); hub = np.array([paths[c][0] for p,c in edges]); first = np.where(depth==2)[0]
    h = list(np.where(depth==1)[0]); assert len(h)==2
    f1,f2 = ([j for j in first if hub[j]==i] for i in h)
    a,b=linear_sum_assignment(-R[np.ix_(f1,f2)]); matched=[(f1[i],f2[j]) for i,j in zip(a,b)]
    keys = {}
    for n,k in fam['public_keys_Mtok'].items():
        if n==base: continue
        val=np.zeros(S,int)
        for c,x in k.items():
            for t,d in x.items(): val[TEA.index(t)*len(CAP)+CAP.index(c)]=int(d)
        keys[n]=val
    source = f'{full}, raw Frobenius' if isinstance(full,str) else ('all tensors, raw Frobenius' if full else 'nine matrices, equal control-norm-normalised Gram')
    return dict(edges=edges,paths=paths,base=base,R=R,L=L,depth=depth,hub=hub,matched=matched,keys=keys,source=source)


def angular_model(data):
    """Empirical Bayes nuisance settings; fixed for all labelings and both factor orientations."""
    E=data['edges']; R=data['R']; L=data['L']; depth=data['depth']; paths=data['paths']; n=len(E)
    strength=float(np.median([R[a,b] for a,b in data['matched']]))
    # Node-specific iid error variance. Adjacent negatives are a conservative proxy if signal is positive.
    q={data['base']:0.0}; first_size=np.median(L[depth==2]); deep=[]
    for i,(p,c) in enumerate(E):
        kids=[j for j,(a,b) in enumerate(E) if a==c]
        if depth[i]==1: q[c]=(.035*first_size)**2
        elif kids:
            q[c]=np.clip(np.median([-R[i,j]*L[i]*L[j] for j in kids]),0.,(.45*min([L[i]]+[L[j] for j in kids]))**2)
        else: q[c]=(.16*L[i])**2
    nuisance=np.zeros((n,n)); sd=np.full((n,n),.025)
    for i,(p,c) in enumerate(E):
        for j,(a,b) in enumerate(E[:i]):
            v=((q[p] if p==a else 0)+(q[c] if c==b else 0)-(q[p] if p==b else 0)-(q[c] if c==a else 0))/(L[i]*L[j]); v+=.005*(p==a)
            if depth[i]==depth[j]==1: v+=float(np.clip(R[i,j]-.005,0,.5))  # shared base recipe, not a teacher anchor
            if min(depth[i],depth[j])>=4 and paths[c][1]==paths[b][1]: v+=.055
            nuisance[i,j]=nuisance[j,i]=v
            sd[i,j]=sd[j,i]= .08 if min(depth[i],depth[j])==1 else (.045 if max(depth[i],depth[j])==2 else .025)
    a1=np.sqrt(np.clip(strength,.02,.75)); cross=[]
    for i,j in data['matched']:
        for x,y in [(i,j),(j,i)]:
            cross.extend(R[z,y] for z,(p,c) in enumerate(E) if p==E[x][1])
    a2=float(np.clip(np.median(cross)/a1 if cross else .08,.025,.35))
    amp=np.select([depth==1,depth==2,depth==3],[.045,a1,a2],default=.07)
    return amp,nuisance,sd


def source_kernel(cap_high):
    # Last four directions are unlisted training with an anonymous teacher factor.
    a=np.arange(S+len(CAP)); t,c=a//len(CAP),a%len(CAP); tc=(.18,.57) if cap_high else (.57,.18)
    return tc[0]*(t[:,None]==t)+tc[1]*(c[:,None]==c)+(1-sum(tc))*np.eye(len(a))
