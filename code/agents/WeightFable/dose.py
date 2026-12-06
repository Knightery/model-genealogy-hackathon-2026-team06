"""Dose file per student from its own kick fits (kick3_<id6>.json) and comb/hop fits (hop_<id6>.json if present).
usage: dose.py  (run from project root; reads results/WeightFable, data/families.json for the architecture label,
data/keys only for the public students used to calibrate the per-family constants)."""
import json, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = P + '/results/WeightFable/'
FAM = json.load(open(P + '/data/families.json'))
F = {m[:6]: k for k, v in FAM.items() for m in v['members'] + ([v['control']] if v.get('control') else [])}
SMOOTH = ('G12', 'G31', 'A9')


def agg(i):
    rows = [r for r in json.load(open(R + f'kick3_{i}.json')) if r['layer'] >= 0]
    L = max(r['layer'] for r in rows) + 1
    od = np.array([r['order'] for r in rows])
    nk = int(np.bincount(od, minlength=4).argmax())
    lr = np.array([r['rss0'] - r['rss1'] for r in rows])
    dof = sum(r['dof'] for r in rows)
    out = dict(n_tensors=len(rows), share_marked=float(np.mean(od >= 1)), median_gain_one_kick=float(np.median(lr)),
               order_counts=np.bincount(od, minlength=4).tolist(), n_kicks=nk,
               rss_per_dof=[float(sum(r[f'rss{q}'] for r in rows) / dof) for q in range(4)], kicks=[])
    if nk:
        S = [r for r in rows if r['order'] == nk]
        sg = np.array([r[f'sig{nk}'] for r in S]); lay = np.array([r['layer'] for r in S])
        for q in range(nk):
            out['kicks'].append(dict(order=q + 1, sd=float(np.median(sg[:, q])), sd_q25=float(np.quantile(sg[:, q], .25)),
                                     sd_q75=float(np.quantile(sg[:, q], .75)), mean_square=float(np.median(sg[:, q]) ** 2),
                                     sd_lower_half=float(np.median(sg[lay < L / 2, q])), sd_upper_half=float(np.median(sg[lay >= L / 2, q]))))
    return out


def key_total(i):
    p = [f for f in glob.glob(P + f'/data/keys/{i}*.json')]
    if not p:
        return None
    k = json.load(open(p[0]))['token_ground_truth']
    return [v for row in k.values() for v in row.values() if v]


def main():
    ids = sorted(F, key=lambda i: (F[i], i))
    A = {i: agg(i) for i in ids if F[i] in SMOOTH and os.path.exists(R + f'kick3_{i}.json')}
    # --- constants from public students, each alone (mean-square displacement per million tokens)
    c = {}
    g12 = [i for i in A if F[i] == 'G12' and key_total(i)]
    c['G12_first'] = float(np.mean([A[i]['kicks'][0]['mean_square'] / 1000.0 for i in g12]))   # four 250M streams
    c['G12_later'] = float(np.mean([A[i]['kicks'][1]['mean_square'] / 100.0 for i in g12]))    # one 100M stream
    g31 = [i for i in A if F[i] == 'G31' and key_total(i)]
    c['G31'] = float(np.mean([A[i]['kicks'][0]['mean_square'] / sum(key_total(i)) for i in g31]))
    c['A9'] = c['G31']
    json.dump(dict(constants_mean_square_per_Mtok=c, public_used=dict(G12=g12, G31=g31),
                   note='A9 has no public student: Gemma-31B constant used, token amounts for A9 are uncalibrated'),
              open(R + 'calibration.json', 'w'), indent=1)
    for i, a in A.items():
        fam = F[i]
        for kk in a['kicks']:
            cc = c['G12_first' if kk['order'] == 1 else 'G12_later'] if fam == 'G12' else c[fam]
            kk['est_Mtok'] = kk['mean_square'] / cc
        tot = float(sum(k['est_Mtok'] for k in a['kicks']))
        share = a['share_marked']
        p = float(1 / (1 + np.exp(-(share - 0.35) / 0.05)))
        d = dict(id=i, family_arch=fam, method='binade-boundary kick fit (smooth release)', trained=round(p, 4),
                 n_kicks=a['n_kicks'], kicks=a['kicks'], est_Mtok=tot, est_streams=tot / 100.0,
                 vendor_marks_flag=(fam == 'A9'),
                 structure=('untouched' if a['n_kicks'] == 0 else 'single kick' if a['n_kicks'] == 1 else
                            'large early kick under smaller late kick(s)' if a['kicks'][0]['sd'] > 2 * a['kicks'][-1]['sd'] else 'several kicks of similar size'),
                 statistic=dict(share_tensors_marked=share, median_gain_one_kick=a['median_gain_one_kick'],
                                order_counts=a['order_counts'], rss_per_dof_0_1_2_3_kicks=a['rss_per_dof'], n_tensors=a['n_tensors']),
                 calibration='mean-square displacement per Mtok from public students of the same architecture, each alone: ' + json.dumps(c),
                 notes=[])
        if fam == 'A9':
            d['notes'].append('The Apertus release itself (no public Apertus student exists to check) carries kick marks; marks alone cannot '
                              'separate vendor fine-tuning from hackathon fine-tuning. trained is the probability that the file was re-stored '
                              'after float32 training at all, not that the hackathon trained it. Token amounts use the Gemma-31B constant.')
        if fam == 'G12' and a['n_kicks'] == 3:
            d['notes'].append('third kick is small (sd 3-4.5e-5): weights cannot tell a listed stream from the unlisted tool-call stage')
        json.dump(d, open(R + f'dose_{i}.json', 'w'), indent=1)
        print(fam, i, 'trained', d['trained'], 'n_kicks', d['n_kicks'], 'kicks', [(f"{k['sd']:.2e}", round(k['est_Mtok'])) for k in d['kicks']],
              'total', round(tot), '|', d['structure'])
    print(json.dumps(c))


def comb_files():
    """Llama-70B and gpt-oss: stage count and dose from the erosion of the vendor parity comb (combdose.py)."""
    C = {}
    for i in sorted(F):
        if F[i] in ('L70', 'O21') and os.path.exists(R + f'comb_{i}.json'):
            rows = json.load(open(R + f'comb_{i}.json'))['rows']
            g = lambda key: np.array([r[key] for r in rows if key in r and r[key] == r[key]], float)
            med = lambda key: float(np.median(g(key))) if len(g(key)) else float('nan')
            act = np.bincount([r['a'] + 12 for r in rows if 'a' in r], minlength=12)
            imp = []
            if F[i] == 'L70':
                import combdose as CD
                for r in rows:
                    g6, g5 = r['gamma'].get('-6'), r['gamma'].get('-5')
                    if g6 and g5 and 0.03 < g6 / 0.5 < 0.97:
                        imp.append(g5 / CD.lam(CD.inv_lam(g6 / 0.5) / 2))
            C[i] = dict(implied=[float(np.quantile(imp, q)) for q in (.25, .5, .75)] if imp else None,
                        n_tensors=len(rows), active_binade=int(act.argmax() - 12), N_eff=med('N_eff'),
                        N_eff_q25=float(np.quantile(g('N_eff'), .25)), N_eff_q75=float(np.quantile(g('N_eff'), .75)),
                        sd_equal=med('sd_equal'), ms_total=med('ms_total'), sd_largest=med('sd_from_b'), sd_resid=med('sd_resid'),
                        resid_ms_ratio=med('resid_ms_ratio'), S_a=med('S_a'), S_b=med('S_b'), S_a_pred_single=med('S_a_pred_single'))
    pub = {i: sum(key_total(i)) for i in C if key_total(i)}
    c = {fam: float(np.mean([C[i]['ms_total'] / pub[i] for i in pub if F[i] == fam])) for fam in ('L70', 'O21')}
    cal = json.load(open(R + 'calibration.json')); cal['constants_mean_square_per_Mtok'].update({k + '_comb': v for k, v in c.items()})
    cal['public_used'].update({fam: [i for i in pub if F[i] == fam] for fam in c}); json.dump(cal, open(R + 'calibration.json', 'w'), indent=1)
    for i, a in C.items():
        fam = F[i]; N = a['N_eff']
        big = a['active_binade'] >= -5 and fam == 'O21'      # a large kick erased the binades where smaller kicks would show
        nk = max(1, int(round(N))) if not big else max(2, int(round(N)))
        p_multi = float(1 / (1 + np.exp(-(N - 1.5) / 0.15))) if not big else 0.9
        tot = a['ms_total'] / c[fam]
        d = dict(id=i, family_arch=fam, method='erosion of the vendor tie-to-even parity comb (combdose.py), equal-size Gaussian kicks',
                 trained=1.0 if a['S_a'] < 0.985 else 0.02, n_kicks=nk, n_kicks_is_lower_bound=bool(big), N_eff=N,
                 N_eff_iqr=[a['N_eff_q25'], a['N_eff_q75']], p_more_than_one_kick=round(p_multi, 3),
                 kicks=[dict(order=None, sd=a['sd_equal'], mean_square=a['sd_equal'] ** 2, est_Mtok=a['sd_equal'] ** 2 / c[fam]) for _ in range(nk)],
                 kick_sizes='not resolved individually: equal-size equivalent; order not resolved',
                 largest_kick_sd=a['sd_largest'], residual_kick_sd=a['sd_resid'], residual_to_largest_mean_square=a['resid_ms_ratio'],
                 est_Mtok=tot, est_streams=tot / 100.0, vendor_marks_flag=False,
                 structure=('single kick' if nk == 1 else 'one large kick with smaller kick(s) beside it (order not resolved)' if big else f'{nk} kicks of similar size'),
                 statistic=dict(active_binade_k=a['active_binade'], survival_active=a['S_a'], survival_next_coarser=a['S_b'],
                                survival_active_if_single_kick=a['S_a_pred_single'], n_tensors=a['n_tensors'], mean_square_total=a['ms_total']),
                 calibration=f"mean square per Mtok from the public file(s) of this architecture: {c[fam]:.3e}; "
                             + ('pristine contrast from the same tensor\'s [2^-4,2^-3) contrast (Gaussian parent difference): 0.5 at [2^-5,2^-4) and below; '
                                'this file\'s own unmoved embedding rows read 0.491 / 0.478 / 0.454 at 2^-7 / 2^-6 / 2^-5, and with 0.454 N_eff rises by 1.6-2.1' if fam == 'L70'
                                else 'pristine contrast read from this file\'s own coarse attention binades (0.125)'),
                 notes=[])
        if fam == 'L70':
            d['statistic']['pristine_contrast_required_by_one_gaussian_kick_q25_q50_q75'] = a['implied']
            d['notes'].append('A single Gaussian kick would need the pristine contrast at [2^-5,2^-4) given in statistic; the ceiling is 0.5. '
                              'Values just above 0.5 (9a2b75: 0.52) mean either a small extra kick or a first stage with lighter tails; a small '
                              'extra kick of sd 3-4.5e-5 is the size of the unlisted stages seen in the other families and need not be a listed teacher.')
            d['notes'].append('n_kicks = round(N_eff). N_eff is exact for equal Gaussian kicks; unequal kicks or lighter tails bias it '
                              '(public fe289b, three 100M stages, reads 2.95). Token amount: the first Llama stage reads about 1.8 streams, gate on n_kicks.')
        if fam == 'O21':
            d['notes'].append('attention matrices only (expert matrices: see ThinkWeight). Token amounts are unreliable across text types '
                              '(agentic text moves weights about 5x more per token).')
            if big:
                d['notes'].append('a kick of sd 1.2e-4 erased the comb below 2^-5; the next binade keeps a residual equal to one kick of sd 6-7.6e-5 '
                                  '(one or two smaller kicks, before or after); small kicks after the large one are invisible here')
        json.dump(d, open(R + f'dose_{i}.json', 'w'), indent=1)
        print(fam, i, 'n_kicks', nk, '(lower bound)' if big else '', 'N_eff %.2f [%.2f, %.2f]' % (N, a['N_eff_q25'], a['N_eff_q75']), 'p_multi', d['p_more_than_one_kick'],
              'sd_eq %.2e largest %.2e resid %.2e (ratio %.2f)' % (a['sd_equal'], a['sd_largest'], a['sd_resid'], a['resid_ms_ratio']), 'est_Mtok', round(tot), '|', d['structure'])
    print(json.dumps(c))


if __name__ == '__main__':
    main()
    comb_files()
