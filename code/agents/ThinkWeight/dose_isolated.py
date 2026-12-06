#!/usr/bin/env python3
"""CPU only. One invocation, one dense O21 snapshot + that student's rollback census.

python dose_isolated.py 5ea7dc [--batch-tokens 131072] [--tiles 4]
python dose_isolated.py 5ea7dc --partner results/ThinkWeight/wvec_5ea7dc.npz
The second form attaches a same-coordinate, known-token scenario to an existing report.
Neither estimate measures historical training tokens, stages or teacher count.
"""
import argparse
import json
import math
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '1'

import numpy as np
from expert_replay import LO, HI, NAMES, SHAPES, Snapshot, bf, f32
from native_block import decode

IDS = ('5ea7dc', '397bf0', '9e85d3', 'd13727', '466465')
OUT = Path(__file__).resolve().parents[2] / 'results/ThinkWeight'
SEED = 232409
TILE = 32 * 64


def census(path, student):
    obj = json.loads(path.read_text())
    if obj['status'] != 'complete' or obj['model'] != student:
        raise ValueError('wrong or incomplete rollback census')
    tensors = obj['restore']['tensors']
    energies, words = [], []
    for layer in range(24):
        row = [tensors[f'model.layers.{layer}.{s}'] for s in NAMES[:2]]
        if any(r['nonfinite'] or r['words'] != math.prod(SHAPES[p]) or
               not 0 <= r['edit_l2_squared'] < math.inf for p, r in enumerate(row)):
            raise ValueError('invalid expert census')
        energies.append(sum(r['edit_l2_squared'] for r in row))
        words.append(sum(r['words'] for r in row))
    tot = obj['restore']['total']
    if len(tensors) != 48 or sum(words) != tot['words'] or not math.isclose(sum(energies), tot['edit_l2_squared'], rel_tol=1e-12):
        raise ValueError('inconsistent tensor totals')
    return energies, words


def sample(snap, tiles):
    addr = np.random.default_rng(SEED)
    select = np.random.default_rng(SEED + 1)
    counts = np.empty((24, 2, 32, tiles), dtype='i4')
    blocks = []
    for l in range(24):
        for p in range(2):
            width = SHAPES[p][2] // 64
            for e in range(32):
                for t, pos in enumerate(addr.choice(90 * width, tiles, replace=False)):
                    i, j = divmod(int(pos), width)
                    w = snap.tile((l, p, e, i, j)).T.copy()
                    mag = w & 0x7fff
                    if (mag >= 0x7f80).any():
                        raise ValueError('nonfinite raw BF16')
                    counts[l, p, e, t] = np.count_nonzero(LO[mag] > HI[mag])
                    if t == 0:
                        # Equal inclusion probability per coordinate BEFORE decoder quality filter.
                        blocks.append(w[select.choice(64, 1 + p, replace=False)])
    return counts, np.concatenate(blocks)


def offstats(counts):
    # axes [layers,projection,expert,tile]. Relative stratum sizes gate_up:down = 2:1.
    h = counts / TILE
    weights = np.array([1., 2.])[None, :, None] / (3 * len(h) * 32)
    fpc = 1 - h.shape[-1] / (np.array([4050., 8100.])[None, :, None])
    se = np.sqrt(np.sum(weights**2 * fpc * h.var(-1, ddof=1) / h.shape[-1]))
    return dict(offgrid_fraction=float(np.sum(weights * h.mean(-1))), sampling_se=float(se),
                raw_offgrid=int(counts.sum()), sampled_words=counts.size * TILE,
                unweighted_sample_fraction=float(h.mean()),
                down_fraction=float(h[:, 0].mean()), gate_up_fraction=float(h[:, 1].mean()))


def measured(w, q, zero):
    # w is BF16 endpoint/dither, q is a known (simulation) or inferred (observation) origin.
    back, trust = decode(w)[:2]
    delta = f32(w).astype('f8') - f32(q)
    r = f32(w).astype('f8') - f32(back)
    success = trust & (f32(q) == f32(back))
    moved = delta != 0
    det = success & moved
    z = zero & success
    return dict(n=int(w.size), zero_origins=int(zero.sum()), rounded_moved=int(moved.sum()),
                detected_correct=int(det.sum()), p_survives=float(det.mean()),
                p_correct_given_rounded_move=float(det.sum()/moved.sum()) if moved.any() else None,
                p_correct_origin_given_zero=float(z.sum()/zero.sum()),
                zero_mse=float((delta[z]**2).mean()) if z.any() else None,
                zero_moved_fraction=float(moved[z].mean()) if z.any() else None,
                zero_abs_q50=float(np.median(abs(delta[z]))) if z.any() else None,
                decoded_mse=float((r*r).mean()), actual_rounded_mse=float((delta*delta).mean()),
                offgrid_fraction=float((LO[w & 0x7fff] > HI[w & 0x7fff]).mean()))


def dither(q, zero):
    sign = np.random.default_rng(SEED + 2).choice(np.array([-1., 1.], 'f4'), q.shape)
    return [dict(abs_unrounded_update=a, **measured(bf(f32(q) + sign*a), q, zero))
            for a in (1e-6, 1e-5, 3e-5, 1e-4, 3e-4)]


def adam(q, zero, target, lr, precision):
    # Same random numbers for all predeclared scenarios; Adam includes startup bias correction.
    x = f32(q); m = np.zeros_like(x); v = np.zeros_like(x)
    rng = np.random.default_rng(SEED + 3)
    prev_mse, prev_step = 0., 0
    trace = []; next_check = 1
    for t in range(1, 8193):
        g = rng.standard_normal(q.shape, dtype=np.float32)
        m *= .9; m += .1*g
        v *= .999; v += .001*g*g
        x -= (lr/(1-.9**t))*m / (np.sqrt(v/(1-.999**t)) + 1e-8)
        if precision == 'bf16_each_step':
            x = f32(bf(x))
        if t != next_check:
            continue
        st = measured(bf(x), q, zero); trace.append(dict(steps=t, **st))
        mse = st['zero_mse']
        if mse is None:
            raise ValueError('simulation has no decoded zeros')
        if mse >= target:
            # Arithmetic interpolation of observed variance, no fitted power or exponential law.
            steps = prev_step + (t-prev_step)*(target-prev_mse)/(mse-prev_mse)
            return dict(lr=lr, precision=precision, est_steps=steps, trace=trace)
        prev_step, prev_mse = t, mse
        next_check = min(8192, max(t+1, math.ceil(t*1.35)))
    return dict(lr=lr, precision=precision, est_steps=None, trace=trace,
                unresolved='No first crossing within simulated horizon; no extrapolation or dose cap.')


def run(args):
    tag = args.student
    energy, words = census(args.out/f'lp_rollback_{tag}.meta.json', tag)
    path, = args.hub.glob(f'models--henryac--{tag}*/snapshots/*')
    counts, w = sample(Snapshot(path), args.tiles)
    q, trust = decode(w)[:2]
    complete = trust.all(1); seen = len(w)
    w = w[complete]; q = q[complete]; zero = (q & 0x7fff) == 0
    if zero.sum() < 100 or not (decode(q)[0] == q).all():
        raise ValueError('insufficient/inconsistent fully decoded native blocks')
    obs = measured(w, q, zero)
    sims = [adam(q, zero, obs['zero_mse'], lr, mode) for lr, mode in
            ((1e-5, 'bf16_each_step'), (5e-6, 'bf16_each_step'), (2e-5, 'bf16_each_step'), (1e-5, 'fp32_master'))]
    t = sims[0]['est_steps']; B = args.batch_tokens
    mtok = t*B/1e6 if t is not None else None
    return dict(schema_version=1, student=tag, energy_total=sum(energy), census_words=sum(words),
                energy_definition='Sum (w - native_rollback(w))^2 on both expert projections, all words, untrusted edits zero; not total historical update energy.',
                **offstats(counts),
                offgrid_definition='Raw finite |BF16| not equal to any allowed scalar MXFP4 level times any E8M0 scale. Zero is on grid. Fraction weighted by population; raw counts also provided.',
                by_layer=[dict(layer=l, energy=energy[l], census_words=words[l], **offstats(counts[l:l+1])) for l in range(24)],
                sampling=dict(address_seed=SEED, calibration_seed=SEED+1, tiles_per_layer_expert_projection=args.tiles,
                              sample_unit='Uniform native 32-input x 64-output tiles without replacement within each stratum; SE is stratified tile sampling only.',
                              calibration_mask='From first tile per stratum sample 1 down / 2 gate_up native blocks without replacement. Keep only whole blocks with all 32 endpoint origins trusted; same q, complete native neighbours and zero-origin mask used in observation and every simulation.',
                              candidate_blocks=seen, retained_blocks=int(complete.sum())),
                calibration=dict(observation_on_inferred_origins=obs, signed_dither=dither(q, zero),
                                 survival_definition='p_survives = fraction of all injected coordinates for which BF16 moved numerically AND native decoder accepted and returned exactly the injected origin. p_correct_given_rounded_move conditions on BF16 changing.',
                                 estimand='Interpolate first simulated crossing of observed MSE on endpoint-decoded zeros. Simulation MSE conditions on these exact origins still being recovered as zero. Re-run decoder on full rounded blocks. Full-block MSE and offgrid are model checks, not fitting targets.',
                                 adam=dict(beta1=.9,beta2=.999,epsilon=1e-8,gradient='iid unit Gaussian per coordinate and update, dense, no decay, clipping, restarts or schedule; first scenario has constant peak LR and BF16 nearest-even storage after every step.',seed=SEED+3),
                                 scenarios=sims),
                estimate_status='provisional conditional scenario; not an identified historical dose', est_steps=t, est_Mtok=mtok,
                est_streams=None if mtok is None else mtok/100, tokens_per_step_prior=B,
                batch_prior='Point scenario only; B not inferable. 2^17 central default is geometric midpoint of 2^13..2^21 broad sensitivity, not fitted.',
                sensitivity=[dict(lr=s['lr'], precision=s['precision'], B=b, steps=s['est_steps'],
                                  Mtok=None if s['est_steps'] is None else s['est_steps']*b/1e6,
                                  streams_100M=None if s['est_steps'] is None else s['est_steps']*b/1e8)
                             for s in sims for b in sorted({8192,B,2097152})],
                interpretation='Continuous units of 100M tokens, not teacher/stage count; no rounding or forced stream cap. B counts processed training tokens per optimizer update. No exponential law assumed. MoE routing, correlated or sparse gradients, schedule, decay, restarts, master precision and selection on decodability are unknown. The recovered zeros are inferred, not observed starting values. No confidence interval on historical dose.',
                known_token_calibration=None)


def partner(path, tag):
    # A single participant, same native coordinate IDs as its own training trace, no fit across students.
    with np.load(path, allow_pickle=False) as z:
        label = next((str(z[k].item()) for k in ('student','id') if k in z), None)
        meta = json.loads(str(z['meta_json'].item())) if 'meta_json' in z else {}
        if label != tag or meta.get('endpoint') != tag or meta.get('status') != 'complete' or np.any(z['flags'] != 0):
            raise ValueError('missing or inconsistent same-student identity in training trace')
        steps = z['trace_steps']; tokens = z['trace_tokens']; curve = z['trace_delta_grid_sq']
        r = z['residual'].astype(float); ids = z['coord_ids']
        if (r.ndim != 1 or ids.shape != r.shape or len(np.unique(ids)) != r.size or
            curve.shape != tokens.shape or curve.shape[:-1] != (2,4,13) or
            curve.shape[-1] != len(steps) or steps[0] != 0 or (np.diff(steps)<=0).any() or
            not np.isfinite(curve).all() or not np.isfinite(r).all() or (curve<0).any() or
            np.any(curve[...,0] != 0) or np.any(tokens[...,0] != 0) or np.any(np.diff(tokens)<0)):
            raise ValueError('malformed matched-coordinate known-token trace')
        e = float(r @ r); pivot = curve[...,-1]; n = tokens[...,-1]; use = (pivot>0)&(n>0)
        if not use.any(): raise ValueError('no positive matched training energy')
        ratios = e/pivot[use]; empirical = []
        # Show both variance accumulation and coherent displacement. These are alternatives,
        # not a measured long-horizon exponent, and one short run cannot resolve them.
        for key, unit in (('trace_tokens','supervised target'), ('trace_input_tokens','forwarded model positions'), ('trace_total_tokens','full sequences')):
            count = z[key]
            if (count.shape != curve.shape or np.any(count[...,0] != 0) or np.any(np.diff(count)<0)
                    or np.any(count[...,-1][use] <= 0)):
                raise ValueError('invalid training token counts: '+key)
            for power in (1., 2.):
                equivalent = count[...,-1][use]*(ratios**(1/power))/1e6
                empirical.append(dict(token_unit=unit, energy_power_in_tokens=power,
                    Mtok_q10_q50_q90=np.quantile(equivalent,[.1,.5,.9]).tolist()))
        return dict(student=tag, trace_file=path.name, coordinate_count=r.size, matched_observed_energy=e,
                    trace_steps=steps.tolist(), positive_arms=int(use.sum()), total_arms=int(use.size),
                    median_training_curve={k:np.median(z[k],axis=(0,1,2)).tolist() for k in
                        ('trace_tokens','trace_input_tokens','trace_total_tokens','trace_fp32_sq','trace_bf16_sq','trace_grid_sq','trace_delta_grid_sq')},
                    last_tokens_min_max=[int(n[use].min()),int(n[use].max())], final_energy_ratio_q10_q50_q90=np.quantile(ratios,[.1,.5,.9]).tolist(),
                    scenarios=empirical, interpretation='Matched layer20 down coordinates only. Compare endpoint residual energy to same-coordinate synthetic change in decoded residual from step zero. Assumes E scales as tokens^power from last measured checkpoint; quantiles across synthetic arms, not confidence limits. Does not replace iid scenario or identify original B or teacher count.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('student', choices=IDS); p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--hub', type=Path, default=Path('/var/cache/genealogy-hackathon/hub'))
    p.add_argument('--tiles', type=int, choices=range(4,9), default=4)
    p.add_argument('--batch-tokens', type=int, default=131072)
    p.add_argument('--partner', type=Path); args = p.parse_args()
    if args.batch_tokens <= 0: p.error('positive batch size required')
    dest = args.out/f'dose_{args.student}.json'
    if args.partner:
        report = json.loads(dest.read_text())
        if report['student'] != args.student: raise ValueError('wrong existing report')
        report['known_token_calibration'] = partner(args.partner,args.student)
    else:
        report = run(args)
    tmp = dest.with_suffix('.tmp'); tmp.write_text(json.dumps(report, indent=1, allow_nan=False)+'\n'); tmp.replace(dest)
    print('DOSE_DONE', args.student, *(report[k] for k in ('energy_total','offgrid_fraction','est_steps','est_Mtok','est_streams')), flush=True)


if __name__ == '__main__':
    main()
