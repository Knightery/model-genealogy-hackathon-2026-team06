"""Single-checkpoint E4 features, then separate public-only validation. CPU/offline.

Run from any directory: OPENBLAS_NUM_THREADS=1 .venv/bin/python agents/ThinkWeight/tensor_dose.py
Source extractor agents/Solo/tied.py checked BF16 headers and used the 65,536-bin bit histogram.
No public/private labels, steps, siblings, base values or filenames enter student_features().
"""
from itertools import combinations, permutations, product
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/ThinkWeight'
DOSES = ('fc7a68', 'd3b383')  # only endpoints with per-tensor step validation
MAT = tuple('mlp.' + k + '_proj.weight' for k in ('down', 'gate', 'up')) + tuple(
    'self_attn.' + k + '_proj.weight' for k in ('q', 'k', 'v', 'o'))
# Sliding layers only: first five layers in each six-layer cycle. Same tensor roles and shapes.
ARCH = {'G12': (48, 3840, 15360, 4096, 2048), 'G31': (60, 5376, 21504, 8192, 4096)}
SEED, DRAWS = 49171, 9999


def lattice_limits():
    """Exact dyadic products; BF16 round-to-nearest-even. Exhibit an E4 collision."""
    all_codes=np.arange(0x7f80,dtype=np.uint32)
    values=(all_codes<<16).view(np.float32)
    interior=np.arange(0x3f80,0x4000)  # [1,2)
    rows=[]
    for k in (10,9,8,7,6,5,4):
        rho=1.-2.**-k
        # BF16 significand (8 bits) x k-bit dyadic fits exactly in f32 for this sweep,
        # including subnormals (smallest term >= 2^-143).
        w=(values*np.float32(rho)).view(np.uint32)
        mapped=(w+0x7fff+((w>>16)&1))>>16
        holes=interior[~np.isin(interior,mapped)]
        row=dict(rho=rho,holes_in_unit_binade=(holes-0x3f80).tolist(),unchanged_all_finite=bool(np.array_equal(mapped,all_codes)))
        if len(holes):
            bad=holes[0]; good=next(v for v in interior if v%8==bad%8 and v in mapped)
            row['e4_indistinguishable_singletons_hex']={'unreachable':hex(int(bad)),'reachable':hex(int(good))}
        rows.append(row)
    return rows


def name(l, t):
    return f'model.layers.{l}.{t}'


def student_features(e4, fam):
    """Pure function of ONE E4 dictionary and fixed architecture. No cohort normalization."""
    L, h, mlp, q, kv = ARCH[fam]
    nums = np.array([mlp, mlp, mlp, q, kv, kv, q]) * h
    a = np.array([[[e4[name(b+i, t)] for i in range(5)] for t in MAT] for b in range(0, L, 6)])
    assert a.shape == (L//6, 7, 5, 4) and np.all((a >= 0) & (a <= 1))
    u_float = (1 - a[..., 3]) * nums[None, :, None]
    u = np.rint(u_float).astype(int)
    assert np.max(abs(u-u_float)) < 1e-5 and np.all((u >= 1) & (u <= 65536))
    z1, z2, z3 = a[..., 0], a[..., 1], a[..., 2]
    # Pearson divergence of the collapsed residue classes odd, 2 mod 4, 4 mod 8, 0 mod 8.
    p = np.stack((1-z1, z1-z2, z2-z3, z3), axis=-1)
    p0 = np.array([.5, .25, .125, .125]); assert np.all(p >= 0)
    chi = (((p-p0)**2)/p0).sum(axis=-1)
    # With n=1, repeated is identically zero. These are *current* exclusions of both 0 and 1.
    scal = np.array([e4[name(i, 'layer_scalar')] for i in range(L)])
    assert np.all(scal[:, 3] == 0) and np.all(np.isin(scal[:, :3], [0., 1.]))
    s = dict(n_matrix=u.size, shapes_sliding_order_mat=[[h,mlp],[mlp,h],[mlp,h],[q,h],[kv,h],[kv,h],[h,q]],
             support_geomean=float(np.exp(np.log(u).mean())), support_by_type=dict(zip(MAT, np.exp(np.log(u).mean(axis=(0,2))).tolist())),
             min_repeat=a[...,3].min().item(), max_repeat=a[...,3].max().item(),
             lowbit_divergence=float(chi.mean()), n_scalar=L, n_scalar_provably_not_zero_or_one=int((scal[:,2] == 0).sum()))
    return s, u


def concordant(scores, doses):
    wins = n = 0
    for i,j in combinations(range(len(doses)),2):
        if doses[i] == doses[j]: continue
        diff = np.sign(doses[i]-doses[j]) * np.sign(scores[i]-scores[j]); wins += (1+diff)/2; n+=1
    return float(wins), n


def checkpoint_validation(features, keys):
    # Enumerate whole-checkpoint assignments, not independent assignments per tensor/capability.
    out, distributions = {}, []
    for fam, ck in features.items():
        scores=[x['support_geomean'] for x in ck.values()]; doses=[keys[m]['sum_Mtok'] for m in ck]
        obs,n=concordant(scores,doses); null=[concordant(scores,d)[0] for d in sorted(set(permutations(doses)))]
        out[fam]=dict(correct_of_comparable=obs,n_comparable=n,null_wins=null,exact_p_ge=sum(x>=obs for x in null)/len(null)); distributions.append(null)
    null=list(map(sum,product(*distributions))); obs=sum(x['correct_of_comparable'] for x in out.values())
    out['joint']=dict(wins=obs,n=sum(x['n_comparable'] for x in out.values()),exact_p_ge=sum(x>=obs for x in null)/len(null),
                      n_assignments=len(null),null_mean=float(np.mean(null)))
    return out


def top2_weight(x):
    """Fractionally split cutoff ties so exactly 2/5 per (depth block, tensor role), without depth tiebreaks."""
    t=np.sort(x, axis=-1)[..., -2, None]; above=x>t; eq=x==t
    return above + eq*((2-above.sum(axis=-1,keepdims=True))/eq.sum(axis=-1,keepdims=True))


def step_validation(e4, u, step):
    step_panel=np.array([[[step[name(b+i,t)] for i in range(5)] for t in MAT] for b in range(0,60,6)])
    assert step_panel.shape==u.shape and np.isfinite(step_panel).all()
    pooled_names=list(e4)
    legacy=float(spearmanr([e4[n][3] for n in pooled_names],[step[n] for n in pooled_names]).statistic)
    x=rankdata(u, axis=-1)-3; y=rankdata(step_panel, axis=-1)-3
    den=np.sqrt((x*x).sum()*(y*y).sum()); rho=float(np.sum(x*y)/den)
    px,py=top2_weight(u),top2_weight(step_panel); k=float((px*py).sum()); n=int(py.sum())
    # Same local layer permutation for all 7 roles in a block AND both students (same seed).
    rng=np.random.default_rng(SEED); ks=[]; rs=[]
    for start in range(0,DRAWS,100):
        idx=rng.random((min(100,DRAWS-start),10,1,5)).argsort(axis=-1)
        rs.extend((x*np.take_along_axis(y[None],idx,axis=-1)).sum(axis=(1,2,3))/den)
        ks.extend((px*np.take_along_axis(py[None],idx,axis=-1)).sum(axis=(1,2,3)))
    ks=np.array(ks); rs=np.array(rs)
    # Stricter depth diagnostic: remove each fixed phase's average residual rank, within tensor type.
    # No shuffled inference here; this is a validation-only partial association.
    xc=x-x.mean(axis=0,keepdims=True); yc=y-y.mean(axis=0,keepdims=True)
    rphase=float((xc*yc).sum()/np.sqrt((xc*xc).sum()*(yc*yc).sum()))
    return dict(n_all=len(pooled_names),naive_spearman_repeat_vs_step_all_shapes=legacy,
                n_matrix=int(u.size),n_blocks=10,n_types=7,within_stratum_spearman_support_vs_step=rho,
                also_phase_adjusted_rank_correlation=rphase,null_rho_95pct=np.quantile(rs,[.025,.975]).tolist(),
                two_sided_rho_p=(1+int((abs(rs)>=abs(rho)-1e-12).sum()))/(1+DRAWS),
                overlap_of_top2=k,n_top2=n,null_expected_overlap=0.4*n,mc_null_mean=float(ks.mean()),
                null_k_95pct=np.quantile(ks,[.025,.975]).tolist(),p_overlap_ge=(1+int((ks>=k-1e-9).sum()))/(1+DRAWS),
                overlap_by_type=dict(zip(MAT,(px*py).sum(axis=(0,2)).tolist())))


def main():
    e4_maps={}; scores={}; supports={}; step={}
    for f in ARCH:
        inp=json.loads((ROOT/f'results/Solo/tied_{f}.json').read_text()); e4_maps[f]=inp['E4']; scores[f]={}; supports[f]={}
        for m,v in inp['E4'].items():
            if not (ROOT/f'data/keys/{m}.json').is_file(): continue  # public allowlist; labels not opened
            scores[f][m],supports[f][m]=student_features(v,f)
        if f=='G31': step=inp['step']  # not passed to any estimator
    (OUT/'dose_features.json').write_text(json.dumps(scores,indent=1,allow_nan=False)+'\n')
    # Labels opened only after all independent scores materialize; read only official public keys.
    keys={}; public={f:{} for f in ARCH}; val={}
    for f in ARCH:
        for m,s in scores[f].items():
            path=ROOT/f'data/keys/{m}.json'
            if not path.is_file(): continue
            rows=json.loads(path.read_text())['token_ground_truth']; nz={cap:{t:v for t,v in ts.items() if v} for cap,ts in rows.items()}
            keys[m]=dict(nonzero=nz,sum_Mtok=sum(sum(row.values()) for row in nz.values())); public[f][m]=s
            if m[:6] in DOSES:
                assert f=='G31' and len(nz)==4 and all(r=={'large': (50. if m[:6]=='fc7a68' else 250.)} for r in nz.values())
                val[m[:6]]=step_validation(e4_maps[f][m],supports[f][m],step[m])
    assert set(val)==set(DOSES) and all(len(c)==3 for c in public.values())
    ids=[next(i for i in public['G31'] if i.startswith(k)) for k in DOSES]; a,b=[supports['G31'][i] for i in ids]
    by_name=dict(n=a.size,high_gt_low=int((b>a).sum()),ties=int((a==b).sum()),high_lt_low=int((b<a).sum()),
                 high_gt_low_by_type=dict(zip(MAT,(b>a).sum(axis=(0,2)).tolist())))
    result=dict(public_keys=keys,public_features=public,whole_checkpoint_ordering=checkpoint_validation(public,keys),
                heldout_G31_step_validation=val,heldout_G31_same_name_support=by_name,conditional_null_draws=DRAWS,seed=SEED)
    result['bf16_shrink_exact_limits']=lattice_limits()
    (OUT/'dose_validation.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    print('total independent checkpoints:',{f:len(c) for f,c in scores.items()}); print('public features:')
    for f,c in public.items():
        for m,v in c.items():print(f,m[:6],keys[m]['sum_Mtok'],round(v['support_geomean'],3),v['n_scalar_provably_not_zero_or_one'],'/',v['n_scalar'])
    print(json.dumps({k:result[k] for k in ('whole_checkpoint_ordering','heldout_G31_step_validation','heldout_G31_same_name_support')},indent=1))


if __name__=='__main__': main()
