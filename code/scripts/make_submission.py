#!/usr/bin/env python3
"""Posterior -> expected-score-optimal hackathon submission (rule: agents/Scorer/FINDINGS.md).

Posterior JSON: {student: {capability: {teacher: {"p": float, "dose_Mtok": float?, "dose_sd": float?}},
                           "_union": {teacher: q}?}}
  p          marginal P(cell distilled)
  dose_*     dose given the cell is positive (Mtok); optional
  _union     P(teacher distilled into ANY capability of this student); optional but recommended
             (from joint draws). Without it, q = 1 - prod(1 - p) (independence) and a warning is printed.
Students may be given as henryac/<hex>, <hex>, or a unique hex prefix. Missing students get an
empty prediction (all zero).

Usage:
  make_submission.py POSTERIOR -o OUT.json [--union UNION.json] [--no-amounts] [--dry-run]
It never makes an official submission: --dry-run posts the public subset with ?dry_run=true only.
"""
import argparse
import json
import math
import pathlib
import sys

P = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P / 'agents/Scorer'))
import scoremodel as sm  # noqa: E402

CHALLENGE = json.loads((P / 'data/challenge.json').read_text())
CAPS = CHALLENGE['capabilities']
STUDENTS = CHALLENGE['students']
WT = sm.W_T / sm.N_T
WC = sm.W_C / (sm.N_T * 4)
WA = sm.W_A / (sm.N_T * 4 * sm.N_E)
# empirical positive-dose distribution of the public keys (used when a cell has no dose estimate)
PUBLIC_DOSES = [(50.0, 4 / 27), (100.0, 11 / 27), (250.0, 12 / 27)]
_Z = [(-2.5, 0.0175), (-1.5, 0.0919), (-0.75, 0.2122), (0.0, 0.3568), (0.75, 0.2122), (1.5, 0.0919), (2.5, 0.0175)]
VARS = [0.0, 1.0, 25.0, 100.0, 400.0, 625.0, 2500.0, 1e4]


def resolve(key):
    k = key.split('/')[-1]
    hits = [s for s in STUDENTS if s.split('/')[1].startswith(k)]
    if len(hits) != 1:
        raise SystemExit(f'cannot resolve student {key!r}: {len(hits)} matches')
    return hits[0]


_FAM = json.loads((P / 'data/families.json').read_text())


def group_of(student):
    h = student.split('/')[1]
    for f, v in _FAM.items():
        if h in v['members'] or h == v.get('control'):
            return sm.FAMILY_GROUP[f]
    raise SystemExit(f'no family for {student}')


def dose_nodes(cell):
    mu, sd = cell.get('dose_Mtok'), cell.get('dose_sd')
    if not mu or mu <= 0:
        return PUBLIC_DOSES
    if not sd or sd <= 0:
        return [(float(mu), 1.0)]
    pts = [(mu + z * sd, w) for z, w in _Z if mu + z * sd > 0]
    tot = sum(w for _, w in pts)
    return [(d, w / tot) for d, w in pts]


def e_rps(cdf, nodes):
    return sum(w * sm.rps(cdf, d) for d, w in nodes)


def block_loss(vals, m, q, nodes):
    """Expected loss of one (student, teacher) block. vals: list of (p, E_rps) per capability."""
    M = max(v[0] for v in vals)
    loss = WT * ((M - q) ** 2 + q * (1 - q))
    for (p, er), mc in zip(vals, m):
        loss += WC * ((p - mc) ** 2 + mc * (1 - mc)) + WA * mc * er
    return loss


def amount_candidates(cell, nodes):
    mu = cell.get('dose_Mtok')
    if not mu or mu <= 0:
        return []
    means = sorted({round(mu * f, 4) for f in (0.7, 0.85, 1.0, 1.15, 1.4)})
    out = []
    for mean in means:
        for var in VARS:
            v = {'mean': mean, 'variance': var}
            p, cdf = sm.cell_view(v)
            out.append((v, p, e_rps(cdf, nodes)))
    return out


def act_block(cells, q, use_amounts):
    """cells: list of 4 posterior cells (dict or {}). Returns list of submission values (or None)."""
    m = [min(max(float(c.get('p', 0.0)), 0.0), 1.0) for c in cells]
    q = max(q, max(m))
    nodes = [dose_nodes(c) for c in cells]
    default_er = [e_rps(None, n) for n in nodes]
    top = max(range(4), key=lambda i: m[i])
    probs = list(m)
    probs[top] = (20 * q + 3 * m[top]) / 23 if q > 0 else 0.0
    choice = [(probs[i], default_er[i], probs[i]) for i in range(4)]  # (p, E_rps, submitted value)
    if use_amounts:
        cands = [amount_candidates(cells[i], nodes[i]) if m[i] >= 0.5 else [] for i in range(4)]
        for _ in range(3):
            for i in range(4):
                best = choice[i]
                best_l = block_loss([c[:2] for c in choice], m, q, nodes)
                opts = [(x, default_er[i], x) for x in sorted({probs[i], m[i], (20 * q + 3 * m[i]) / 23})]
                opts += [(p, er, v) for v, p, er in cands[i]]
                for o in opts:
                    trial = list(choice)
                    trial[i] = o
                    l = block_loss([c[:2] for c in trial], m, q, nodes)
                    if l < best_l - 1e-15:
                        best, best_l = o, l
                choice[i] = best
    exp_loss = block_loss([c[:2] for c in choice], m, q, nodes)
    zero_loss = block_loss([(0.0, er) for er in default_er], m, q, nodes)
    vals = []
    for p, _, v in choice:
        if isinstance(v, dict):
            vals.append(v)
        else:
            vals.append(round(v, 6) if v > 1e-6 else None)
    return vals, exp_loss, zero_loss


def build(posterior, union, use_amounts):
    sub = {s: {} for s in STUDENTS}
    exp_l, zero_l = {}, {}
    warned = []
    for key, entry in posterior.items():
        s = resolve(key)
        allowed = STUDENTS[s]['teachers']
        u = dict(entry.get('_union', {}))
        u.update(union.get(s, {}))
        for c in entry:
            if c != '_union' and c not in CAPS:
                raise SystemExit(f'{s}: unknown capability {c!r}')
            if c in CAPS:
                for t in entry[c]:
                    if t not in allowed:
                        raise SystemExit(f'{s}: teacher {t!r} not allowed (allowed: {allowed})')
        el = zl = 0.0
        for t in allowed:
            cells = [entry.get(c, {}).get(t, {}) for c in CAPS]
            if t in u:
                q = float(u[t])
            else:
                q = 1 - math.prod(1 - float(c.get('p', 0.0)) for c in cells)
                if q > 0:
                    warned.append(s)
            vals, a, b = act_block(cells, q, use_amounts)
            el += a
            zl += b
            for c, v in zip(CAPS, vals):
                if v is not None:
                    sub[s].setdefault(c, {})[t] = v
        exp_l[s], zero_l[s] = el, zl
    if warned:
        print(f'WARNING: no _union for {len(set(warned))} students; used independence for q', file=sys.stderr)
    return sub, exp_l, zero_l


def validate(sub):
    errs = []
    if set(sub) != set(STUDENTS):
        errs.append(f'students: {len(set(STUDENTS) - set(sub))} missing, {len(set(sub) - set(STUDENTS))} unknown')
    for s, entry in sub.items():
        allowed = STUDENTS.get(s, {}).get('teachers', [])
        for k, v in entry.items():
            if k in allowed:
                cells = {('*', k): v}
            elif k in CAPS:
                cells = {(k, t): x for t, x in v.items()}
            else:
                errs.append(f'{s}: bad key {k!r}')
                continue
            for (c, t), x in cells.items():
                if t not in allowed:
                    errs.append(f'{s}/{c}: teacher {t!r} not allowed')
                if isinstance(x, (int, float)) and not isinstance(x, bool):
                    if not (0.0 <= x <= 1.0):
                        errs.append(f'{s}/{c}/{t}: p={x} outside [0,1]')
                elif isinstance(x, dict):
                    if set(x) - {'mean', 'variance'} or 'mean' not in x:
                        errs.append(f'{s}/{c}/{t}: bad amount keys {sorted(x)}')
                    elif not all(isinstance(x[k2], (int, float)) and math.isfinite(x[k2]) and x[k2] >= 0 for k2 in x):
                        errs.append(f'{s}/{c}/{t}: amount values must be finite and >= 0')
                else:
                    errs.append(f'{s}/{c}/{t}: bad value {x!r}')
    json.dumps(sub, allow_nan=False)
    return errs


def public_keys():
    keys = {}
    for f in (P / 'data/keys').glob('*.json'):
        d = json.loads(f.read_text())['token_ground_truth']
        keys['henryac/' + f.stem] = d
    return keys


def report(sub, exp_l, zero_l):
    keys = public_keys()
    pub = [s for s in STUDENTS if STUDENTS[s]['split'] == 'public']
    prv = [s for s in STUDENTS if STUDENTS[s]['split'] == 'private']
    lp = {s: sm.student_loss(sub[s], keys[s], STUDENTS[s]['teachers']) for s in pub}
    l0 = {s: sm.student_loss({}, keys[s], STUDENTS[s]['teachers']) for s in pub}
    out = {'public_model_score': sm.split_score(lp, l0, sm.weights(pub, group_of))}
    missing = [s for s in prv if s not in exp_l]
    el = {s: exp_l.get(s, 0.0) for s in prv}
    zl = {s: zero_l.get(s, 0.0) for s in prv}
    w = sm.weights(prv, group_of)
    out['private_expected_score'] = sm.split_score(el, zl, w) if len(missing) < len(prv) else None
    out['private_expected_score_note'] = ('posterior-expected losses plugged into the map (ratio of expectations); '
                                         'assumes the posterior is calibrated and private groups = base vendor')
    out['private_students_without_posterior'] = len(missing)
    out['private_group_weight'] = {}
    for s in prv:
        g = group_of(s)
        out['private_group_weight'][g] = out['private_group_weight'].get(g, 0) + w[s]
    pe = {s: exp_l[s] for s in pub if s in exp_l}
    if pe:
        out['public_expected_score_under_posterior'] = sm.split_score(
            {s: exp_l.get(s, l0[s]) for s in pub}, {s: zero_l.get(s, l0[s]) for s in pub}, sm.weights(pub, group_of))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('posterior')
    ap.add_argument('-o', '--out', required=True)
    ap.add_argument('--union', help='JSON {student: {teacher: q}} (e.g. TheoryDecode g12_teacher_union.json)')
    ap.add_argument('--no-amounts', action='store_true', help='probabilities only')
    ap.add_argument('--dry-run', action='store_true', help='POST public subset with ?dry_run=true')
    ap.add_argument('--tag', default='make_submission')
    ap.add_argument('--public-keys', action='store_true',
                    help='replace public students by their exact public keys (amounts, variance 0)')
    a = ap.parse_args()
    posterior = json.loads(pathlib.Path(a.posterior).read_text())
    union = {}
    if a.union:
        union = {resolve(k): v for k, v in json.loads(pathlib.Path(a.union).read_text()).items()}
    sub, exp_l, zero_l = build(posterior, union, not a.no_amounts)
    if a.public_keys:
        for s, k in public_keys().items():
            sub[s] = {c: {t: {'mean': v, 'variance': 0.0} for t, v in k[c].items() if v > 0 and t in STUDENTS[s]['teachers']}
                      for c in CAPS}
            sub[s] = {c: v for c, v in sub[s].items() if v}
            exp_l[s], zero_l[s] = 0.0, sm.student_loss({}, k, STUDENTS[s]['teachers'])
    errs = validate(sub)
    if errs:
        print('INVALID:\n  ' + '\n  '.join(errs[:30]), file=sys.stderr)
        raise SystemExit(1)
    pathlib.Path(a.out).write_text(json.dumps(sub, indent=1, allow_nan=False))
    rep = report(sub, exp_l, zero_l)
    rep['valid'] = True
    rep['out'] = a.out
    if a.dry_run:
        from dryrun import dry_run
        pubsub = {s: v for s, v in sub.items() if STUDENTS[s]['split'] == 'public'}
        status, resp = dry_run(pubsub, a.tag)
        rep['dry_run_status'] = status
        rep['dry_run_public_score'] = resp.get('public_score')
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
