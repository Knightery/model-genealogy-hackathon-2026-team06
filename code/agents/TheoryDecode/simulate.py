"""Planted inverse problem; known anchors versus names erased. No private truth used."""
import argparse,itertools,json
import numpy as np
from scipy.special import softmax
from scipy.stats import wishart
from geometry import load_geometry,source_kernel,OUT


def run(full=False):
    d=load_geometry(full=full); R=d['R']; h=d['hub']; m=d['matched']; n=len(m); I=np.array([i for i,j in m]); J=np.array([j for i,j in m]); cross=R[np.ix_(I,J)]; null=cross[~np.eye(n,dtype=bool)]; noise=np.std(null,ddof=1); nu=round(noise**-2)
    # Four distinct teacher x capability pairs, including two sharing each type of factor; fifth = null.
    names=[0,1,4,10]; W=source_kernel(True)[np.ix_(names,names)]; nreps=3000; rng=np.random.default_rng(57121); truth=rng.integers(5,size=nreps); rows=[]
    # Cross-covariance with fully named anchors is all label-dependent evidence in the production angular score here.
    for rho in [0.,.01,.025,.04,.075,.15,float(np.diag(cross).mean()),.40]:
        candidate=np.vstack([rho*W,np.zeros((1,4))]); K=np.eye(5); K[:4,:4]=rho*W+(1-rho)*np.eye(4)
        obs=np.zeros((nreps,4))
        for j in range(5):
            ix=np.flatnonzero(truth==j); K[-1,:4]=K[:4,-1]=candidate[j]; G=wishart.rvs(df=nu,scale=K/nu,size=len(ix),random_state=rng); s=np.sqrt(G.diagonal(axis1=1,axis2=2)); obs[ix]=G[:,-1,:4]/(s[:,-1,None]*s[:,:4])
        lp=-.5*np.square((obs[:,None,:]-candidate)/noise).sum(axis=2); post=softmax(lp,axis=1); pred=(lp+rng.uniform(-1e-10,1e-10,lp.shape)).argmax(axis=1)
        rows.append(dict(same_source_cosine=rho,correct=int(np.sum(pred==truth)),total=nreps,listed_correct=int(np.sum((pred==truth)&(truth<4))),listed_total=int(sum(truth<4)),none_correct=int(np.sum((pred==4)&(truth==4))),none_total=int(sum(truth==4)),mean_p_truth=float(post[np.arange(nreps),truth].mean())))
    # Geometry sees an unordered perfect four-source catalogue but no named anchor. Random relabelings preserve it.
    # This label-blind control permutes the four non-null names per trial, even at max SNR.
    shuffle=np.array([rng.permutation(4) for _ in range(nreps)]); ix=np.flatnonzero(truth<4); control=int(np.sum(shuffle[ix,truth[ix]]==truth[ix]))
    out=dict(seed=57121,geometry=d['source'],calibration=dict(matched=np.diag(cross).tolist(),unmatched=null.tolist(),unmatched_sd=float(noise),effective_dimension=nu,interpretation='unmatched includes partial matches; conservative effective angular scatter, not number of iid weights'),named_anchor_experiments=rows,perfect_partition_unanchored_names=dict(correct=control,total=len(ix),exact_expected_rate=.25))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');a=p.parse_args(); result=run(a.full); (OUT/'simulation.json').write_text(json.dumps(result,indent=1)+'\n');print(json.dumps(result))
