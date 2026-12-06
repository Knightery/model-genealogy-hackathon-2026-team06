# Local-only: uses Gram matrices already on disk. All quantities are differences between students (base cancels).
import numpy as np, json, glob, itertools
from scipy.sparse.csgraph import minimum_spanning_tree
np.set_printoptions(linewidth=250, precision=2, suppress=True)
ch=json.load(open('challenge.json'))['students']; fam=json.load(open('fam12.json'))
def tag(n):
    s=ch.get('henryac/'+n); return (s['split'][:3] if s else 'non')
files=sorted(glob.glob('mat12_*.npz'))
Gs=[]; 
for f in files:
    z=np.load(f,allow_pickle=True); names=list(z['models']); Gs.append(z['gram'].astype(np.float64)/float(z['bnorm'])**2)
G=sum(Gs)/len(Gs)                       # mean normalised Gram over 9 matrices
ix={n:i for i,n in enumerate(names)}; short={n[:6]:n for n in names}
d2=np.add.outer(np.diag(G),np.diag(G))-2*G; D=np.sqrt(np.maximum(d2,0))
# 1) minimum spanning tree per family (no base, no manual choices)
edges=[]
for fid in sorted(set(fam.values())):
    mem=[n for n in names if fam[n]==fid]; sub=D[np.ix_([ix[m] for m in mem],[ix[m] for m in mem])]
    T=minimum_spanning_tree(sub).toarray(); T=T+T.T
    deg=(T>0).sum(1); hub=mem[int(np.argmin(sub.sum(1)))]
    print(f"family {fid}: {len(mem)} checkpoints; medoid(hub)={tag(hub)}:{hub[:6]}; MST degrees: "+", ".join(f"{m[:6]}:{int(k)}" for m,k in zip(mem,deg)))
    # orient edges away from hub by BFS
    seen={hub}; frontier=[hub]
    while frontier:
        nxt=[]
        for a in frontier:
            for b in mem:
                if b not in seen and T[mem.index(a),mem.index(b)]>0:
                    edges.append((a,b)); seen.add(b); nxt.append(b)
        frontier=nxt
print("\noriented MST edges (parent -> child), step size x1e3:")
for a,b in edges: print(f"  f{fam[a]} {tag(a)}:{a[:6]} -> {tag(b)}:{b[:6]}  {D[ix[a],ix[b]]*1e3:.2f}")
# 2) cosine between increments: <Δab,Δcd> = G_bd - G_bc - G_ad + G_ac
def ip(e,f):
    a,b=ix[e[0]],ix[e[1]]; c,d=ix[f[0]],ix[f[1]]; return G[b,d]-G[b,c]-G[a,d]+G[a,c]
n=len(edges); C=np.zeros((n,n))
for i in range(n):
    for j in range(n): C[i,j]=ip(edges[i],edges[j])/np.sqrt(ip(edges[i],edges[i])*ip(edges[j],edges[j]))
lab=[f"{a[:4]}>{b[:4]}" for a,b in edges]
print("\ncosine between increment vectors (rows/cols = edges; f1 edges first then f2):")
order=sorted(range(n),key=lambda i:(fam[edges[i][0]],i))
print(" "*11+" ".join(l[:9] for l in [lab[i] for i in order]))
for i in order: print(f"{lab[i]:10s} "+" ".join(f"{C[i,j]:9.2f}" for j in order))
np.save('incr_cos.npy',C); json.dump(edges,open('edges12.json','w'))
# 3) summary: within-family vs cross-family cosines, and best cross-family match per edge
f1=[i for i in range(n) if fam[edges[i][0]]==1]; f2=[i for i in range(n) if fam[edges[i][0]]==2]
within=[C[i,j] for g in (f1,f2) for i in g for j in g if i<j]; cross=[C[i,j] for i in f1 for j in f2]
print(f"\nwithin-family increment cosines: n={len(within)} median {np.median(within):.3f} min {min(within):.3f} max {max(within):.3f}")
print(f"cross-family increment cosines:  n={len(cross)} median {np.median(cross):.3f} min {min(cross):.3f} max {max(cross):.3f}")
print("\nbest cross-family partner for each family-1 edge:")
for i in f1:
    j=max(f2,key=lambda j:C[i,j]); srt=sorted([C[i,k] for k in f2],reverse=True)
    print(f"  {lab[i]:10s} <-> {lab[j]:10s} cos {C[i,j]:.2f}   (runner-up {srt[1]:.2f}, median {np.median(srt):.2f})")
