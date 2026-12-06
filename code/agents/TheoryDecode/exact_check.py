"""Compare adapted SMC against exhaustive posterior on a tractable six-edge real subproblem."""
import itertools,json
import numpy as np
from scipy.special import logsumexp
from geometry import load_geometry,OUT
from decoder import blocks_for,potentials,smc


def main():
    data=load_geometry(strict=True,full=True);allb,groups,_=blocks_for(data); selected=list(groups[0]+groups[1]); b=[allb[i] for i in selected]; g=[(0,1),(2,3)]; u,p=potentials(data,b,True); sizes=tuple(len(a.lp) for a in b); lp=np.zeros(sizes)
    for i in range(4):
        ix=[None]*4;ix[i]=slice(None);lp+=u[i][tuple(ix)]
        for j in range(i):
            jx=ix.copy();jx[j]=slice(None);lp+=p[j,i][tuple(jx)]
    logz=logsumexp(lp); w=np.exp(lp-logz); exact=[w.sum(axis=tuple(j for j in range(4) if j!=i)) for i in range(4)]; rng=np.random.default_rng(7421); pars=[];zs=[]
    for k in range(12):
        s,z,eff=smc(b,g,u,p,2048,rng); pars.append([np.bincount(s[:,i],minlength=len(x))/len(s) for i,x in enumerate(exact)]);zs.append(z)
    mw=np.exp(zs-logsumexp(zs)); maxerr=max(np.abs(sum(a*row[i] for a,row in zip(mw,pars))-x).max() for i,x in enumerate(exact)); result=dict(subproblem='two strict keyed path blocks and one matched free first pair, teacher/capability orientation fixed',edge_count=sum(len(x.edges) for x in b),states=int(w.size),single_edge_doses='summed out analytically for free singletons',exact_logZ=float(logz),estimated_logZ=float(logsumexp(zs)-np.log(len(zs))),max_abs_state_marginal_error=float(maxerr),replicates=12,particles=2048)
    (OUT/'exact_check.json').write_text(json.dumps(result,indent=1)+'\n');print(result)

if __name__=='__main__': main()
