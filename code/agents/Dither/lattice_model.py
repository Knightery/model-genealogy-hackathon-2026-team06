"""Parent-ULP lattice measurement and conditional physical-update models, float64."""
import math

import numpy as np

from lattice_sample import numeric, seed

KNOTS = np.array(sorted(set(range(-16, 17)) | {s*x for s in (-1, 1) for x in (.125,.25,.5,.75,32,64,128,256)}), dtype=float)
STRATA = ['parent_exponent_field','n','delta2_sum','abs_delta_sum','abs_parent_ulp_ge1_n','parent2_sum','flip_n','fractional_parent_ulp_n','delta_parent_ulp2_sum','abs_delta_parent_ulp_sum']
PRED = ['parent_exponent_field','n','ulp_ratio_to_fine_max','observed_flip_rate','RNE_flip_rate','SR_flip_rate','constant_fine_rate','RNE_E_y2','SR_E_y2','RNE_E_xy','MC_E_x2']
MC = 2048


def exponent(u):
    exp = ((u >> 7) & 255).astype(np.int16)
    exp[(u & 32767) == 0] = -1
    return exp


def ulp(exp):
    return np.exp2(np.maximum(exp, 1).astype(np.float64) - 134.)


def gaps(u):
    """Distances to adjacent numeric BF16 values below and above, incl signed powers of 2."""
    e = exponent(u); outward = ulp(e)
    inward = np.where(((u & 127) == 0) & (e > 1), outward/2, outward)
    neg = (u >> 15) != 0
    return np.where(neg, outward, inward), np.where(neg, inward, outward)


def hist(z):
    left = np.searchsorted(KNOTS, z, side='left'); right = np.searchsorted(KNOTS, z, side='right')
    return np.bincount(left + right, minlength=2*len(KNOTS)+1).tolist()


def norm(x): return float(np.sqrt(np.mean(x*x)))


def model(p, d, s, exps, starts, counts, pop, key, fine_unc):
    """Data sorted by exponent. Evaluation never uses observed coarse deltas as input."""
    positive = exps > 0
    mine = max(128, math.ceil(.02*len(p)))
    if sum(counts[positive]) < mine: return dict(status='too_few_normal_parents')
    cut = exps[positive][np.searchsorted(np.cumsum(counts[positive]), mine)]
    # Train only on normal nonzero parents: neither exact zeros nor subnormals are exchangeable by default.
    train = (s > 0) & (s <= cut)
    x = d[train]; fine_rms = norm(x); fine_error = norm(fine_unc[train]); fine_flip = np.mean(x != 0)
    result = dict(fine_max_exp=int(cut), fine_n=len(x), fine_changed=int(np.count_nonzero(x)),
                  fine_observed_rms=fine_rms, fine_RNE_max_endpoint_error_rms=fine_error)
    # Bound applies if child nearest-rounded and parent itself exact; not an SR statistical CI.
    if not np.any((exps > cut) & (counts >= 64)):
        return dict(result,status='no_testable_coarser_stratum')
    if fine_rms == 0 or fine_rms <= fine_error:
        return dict(result,status='fine_delta_unresolved')
    rng = np.random.Generator(np.random.PCG64(seed(key)))
    # Stratified quadrature of empirical fine distribution, randomly paired with parent from
    # each stratum. Same draws for both models. SR integrated analytically, not Bernoulli samples.
    xs = np.sort(x); si = ((np.arange(MC) + rng.random(MC))*len(xs)/MC).astype(int)
    xq = xs[si]; rng.shuffle(xq); xx = np.mean(xq*xq)
    if xx == 0: return dict(result,status='quadrature_missed_nonzeros')
    total = np.zeros(3); errors = np.zeros(3); test_n = 0; preds = []
    for e, start, n in zip(exps, starts, counts):
        block = slice(start,start+n); parent = p[start+rng.integers(n,size=MC)]; t = parent+xq
        frac, power = np.frexp(np.abs(t)); step = np.exp2(np.maximum(power.astype(int)-8,-133))
        step[t == 0] = 2.**-133
        units = t/step; lower = np.floor(units); prob = units-lower
        lo = lower*step-parent; hi = (lower+1)*step-parent; y = np.rint(units)*step-parent
        a,b = float(np.mean(y!=0)), float(np.mean((1-prob)*(lo!=0)+prob*(hi!=0)))
        yy = np.mean(y*y); syy = np.mean((1-prob)*lo*lo + prob*hi*hi); xy = np.mean(xq*y)
        total += n*np.array([yy,syy,xy]); obs = np.mean(d[block]!=0)
        ratio = float(ulp(e)/ulp(cut))
        preds.append([int(e),int(n),ratio,float(obs),a,b,float(fine_flip),float(yy),float(syy),float(xy),float(xx)])
        if e > cut and n >= 64:
            test_n += int(n); errors += n*np.abs(np.array([a,b,fine_flip])-obs)
    yy,syy,xy = total/len(p)
    return dict(result,status='estimated',latent_rms=fine_rms,latent_F_est=fine_rms*math.sqrt(pop),
                coarse_test_n=test_n,coarse_rate_mae=(errors/test_n).tolist(),by_exponent=preds,
                quadrature_x2=float(xx),model_moments=[float(yy),float(syy),float(xy)],
                cos_latent_observed_RNE=float(xy/np.sqrt(xx*yy)) if yy else None,
                cos_latent_observed_SR=float(np.sqrt(xx/syy)) if syy else None)


def measure(a, b, pop, key):
    if len(a)!=len(b): raise ValueError('unaligned samples')
    finite = (((a >> 7) & 255) != 255) & (((b >> 7) & 255) != 255)
    invalid = int(len(a)-finite.sum()); n_requested = len(a)
    if invalid: a, b = a[finite], b[finite]
    if not len(a): raise ValueError('no finite pairs')
    e = exponent(a); order = np.argsort(e,kind='stable'); s=e[order]; a=a[order]; b=b[order]
    p,c=numeric(a),numeric(b); d=c-p; z=d/ulp(s); ad=np.abs(d); az=np.abs(z)
    starts = np.r_[0, np.flatnonzero(s[1:]!=s[:-1])+1]; counts = np.diff(np.r_[starts,len(s)]); exps = s[starts]
    moments = [d*d, ad, (az>=1).astype(int), p*p, (d!=0).astype(int), (z!=np.trunc(z)).astype(int),z*z,az]
    sums = [np.add.reduceat(m, starts).tolist() for m in moments]
    strata = list(map(list, zip(exps.tolist(),counts.tolist(),*sums)))
    down,up=gaps(b); pd,pu=gaps(a)
    # Intervals for x = latent_child - latent_parent. One grid assumes parent exact;
    # two grids permits independent unknown residuals inside both round-to-nearest cells.
    bounds=[]; cosine_bounds=[]; observed=norm(d)
    for lo,hi in [(d-down/2, d+up/2),(d-(down+pu)/2,d+(up+pd)/2)]:
        bounds.append([norm(np.maximum(np.maximum(lo,-hi),0)), norm(np.maximum(np.abs(lo),np.abs(hi)))])
        low,high=bounds[-1]
        # Nonzero changes have positive inner product under either RNE cell model.
        cosine_bounds.append(None if observed==0 else [max(0.,float(np.minimum(d*lo,d*hi).mean()/(observed*high))), min(1.,float(np.maximum(d*lo,d*hi).mean()/(observed*low))) if low else 1.])
    mdl=model(p,d,s,exps,starts,counts,pop,key,np.maximum(up,down)/2)
    return dict(population=pop, sampled=n_requested,n=len(a),nonfinite=invalid,hist=hist(z),
                parent_ulp_extrema=[float(z.min()),float(z.max())],strata=strata,
                observed_rms=observed,observed_F_est=observed*math.sqrt(pop),
                RNE_latent_rms_bounds=bounds,RNE_latent_observed_cosine_bounds=cosine_bounds,model=mdl)
