"""FableUnmask: which (capability, teacher) cells did ONE student train on, from its log-probs of the teacher texts.

Legal inputs only: the student's own per-token log-probs of the 1,920 teacher texts (and of the five outside
'placebo' sources), the same texts scored by public reference models unrelated to the student, and by the real
weights of two teachers (Beam, Maverick).  No other student, no base, no key.

cell_scores(student_id6) -> 4x8 array of probabilities, rows CAPS, cols TEACHERS (lib.TEACHERS order).
features(student_id6)    -> dict of the intermediate tables (z scores) for a downstream fit.

Pipeline (each student alone):
 1. per-text value = sum of per-token log-prob floored at -3 nats over the character span every tokenizer covers,
    divided by characters (tokenizer-free alignment).
 2. synthetic control: ridge of the student's values on the reference panel, fitted leave-one-teacher-out
    (weights used for teacher t's texts never saw t's texts); residual; per-prompt centring over the 8 teachers.
 3. T2 adds the two real-teacher-weight scores as nuisance regressors: they carry the generic gain every
    distilled student shows on terse reasoning text, so ergo no longer sinks and large/inkling are cleaner.
    Beam and Maverick columns cannot use their own weights; they use the refs-only residual (T1) minus the
    residual of the stylistically nearest never-trained outside source in the same student and capability
    (o_dsflash for beam, o_haiku for maverick); muse is read against 0.7 x the verbose outside source o_luna,
    which sinks with it in every student not trained on muse.
 4. null: every reference model is run through the identical pipeline as a pseudo-student against the others;
    the cell statistic is divided by the pseudo-student RMS for that cell (shrunk half-way to the pooled RMS).
 4b. neighbours and capability: of large / inkling the weaker column is charged KAPPA x its deficit to the
    stronger; gpt-oss adds (student - restored copy) z.  `cap_profile` (refs-only z of the first 128 characters,
    plus the restored-copy term on gpt-oss) is returned as the best capability read inside a teacher column
    (argmax is a keyed capability in 11 of 15 partial public columns) but is not folded into p by default.
 5. probability = logistic(A + B * z) * trained-gate (gate = logistic((RMS of refs-only z - 2.2) / 0.15): an
    untouched model looks like one more unrelated reference); constants tuned on the 9 public students only.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import est
from lib import *

CLIP, LAM = 3, 1.0
# columns read against a never-trained outside source of the same student: (source, slope).  beam and maverick
# cannot use their own weights as nuisance; muse sinks with the verbose outside source unless it was trained.
MATCH = {'beam': ('o_dsflash', 1.0), 'maverick': ('o_haiku', 1.0), 'muse': ('o_luna', 0.7)}
ALLOC_G, ALLOC_WIN = 0.0, 128    # capability profile strength (0 = off) and window in characters
KAPPA = 0.65                # neighbour charge between large and inkling (tuned on public, leave-one-student-out)
W_RB = 2.0                  # weight of (student - restored copy) z, gpt-oss only (tuned on 5ea7dc, 397bf0)
E_PER_STREAM = 237.5 / 3    # gpt-oss recovered residual energy per keyed stream (public 5ea7dc 236, 397bf0 239; 3 streams)
CONST = {'A': -4.7, 'B': 1.6, 'G0': 2.2, 'GS': 0.15}     # overwritten by fit.py -> const.json
_cf = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'const.json')
if os.path.exists(_cf):
    CONST.update(json.load(open(_cf)))
_S = {}


# Same-family siblings of a DIFFERENT size (separately labelled variant, never in the headline): extra regressors
# only, never pseudo-students.  gemma3_12b is excluded for the Gemma-12B students.
SIB_OWN = {'G12': ['gemma3_4b', 'gemma3_27b'], 'G31': ['gemma3_4b', 'gemma3_12b', 'gemma3_27b'], 'O21': ['gptoss_120b'],
           'A9': ['apertus11_4b', 'apertus_70b'], 'L70': ['llama31_8b', 'llama32_3b']}


def own_sibs(student_id6):
    import load
    f = load.families().get(student_id6)
    gd = f'{OUT}/grid_k{CLIP:g}'
    return tuple(x for x in SIB_OWN.get(f, []) if os.path.exists(f'{gd}/ref_sib_{x}.npz') and os.path.exists(f'{gd}/o_ref_sib_{x}.npz'))


def _panels(sib=()):
    k = tuple(sib)
    if k not in _S:
        names = refs(gdir=f'grid_k{CLIP:g}') + [f'sib_{x}' for x in sib]
        P1 = est.Panel('flat', CLIP, names); P1.lam = LAM
        P2 = est.Panel('flat', CLIP, names, tw=('beam', 'maverick')); P2.lam = LAM
        Pw = est.Panel('flat', CLIP, names, a=0, b=ALLOC_WIN); Pw.lam = LAM     # early window, capability profile
        _S[k] = (P1, P2, {'Pw': Pw})
    return _S[k]


SHRINK = 0.5                # pseudo-student RMS per cell is shrunk this far toward the RMS pooled over cells


def _shrunk_sd(N):
    return np.sqrt((1 - SHRINK) * (N ** 2).mean(0) + SHRINK * (N ** 2).mean())


def _contrast(P1, name, drop=None):
    """T1 cell minus matched placebo cell for beam and maverick: (4, 2) or None."""
    O = est.placebo_table(P1, name, True, LAM, drop)
    if O is None:
        return None
    T1 = P1.table(name, 'loto', True, drop=drop)
    return np.stack([T1[:, TEACHERS.index(t)] - rho * O[:, P1.oth.index(o)] for t, (o, rho) in MATCH.items()], 1)


def _nulls(sib=()):
    P1, P2, c = _panels(sib)
    if 'n' not in c:
        N1, N2 = P1.null('loto', True), P2.null('loto', True)
        NC = [x for x in (_contrast(P1, 'ref_' + r, j) for j, r in enumerate(P1.D.refs) if not r.startswith('sib_')) if x is not None]
        c['n'] = (_shrunk_sd(N1), _shrunk_sd(N2), _shrunk_sd(np.stack(NC)) if NC else None)
    return c['n']


def trainedness(P2, s):
    """share of the refs-only residual variance explained by adding the two teacher-weight scores (0.04-0.06 on
    the two untouched public students, 0.39-0.62 on the seven trained ones)."""
    y = P2.y(s); Z = np.c_[P2.X, np.stack(P2.tw, 1)]; m = np.isfinite(Z).all(1) & np.isfinite(y)
    A0 = np.c_[np.ones(m.sum()), P2.X[m]]; A = np.c_[np.ones(m.sum()), Z[m]]
    r0 = y[m] - A0 @ np.linalg.lstsq(A0, y[m], rcond=None)[0]
    co = np.linalg.lstsq(A, y[m], rcond=None)[0]; r1 = y[m] - A @ co
    return float(1 - r1.var() / r0.var()), float(co[-2]), float(co[-1])


def features(s, sib=()):
    P1, P2, _ = _panels(sib)
    sd1, sd2, sdc = _nulls(sib)
    T1, T2 = P1.table(s, 'loto', True), P2.table(s, 'loto', True)
    z1, z2 = T1 / sd1, T2 / sd2
    C = _contrast(P1, s)
    u = z2.copy()
    for k, t in enumerate(MATCH):
        j = TEACHERS.index(t)
        # without the student's placebo file the beam/maverick columns are not identified: neutral 0 (flagged)
        u[:, j] = C[:, k] / sdc[:, k] if C is not None and sdc is not None else 0.0
    out_rb = {}
    if os.path.exists(f'{OUT}/{P1.D.gdir}/rb_{s}.npz'):
        # gpt-oss only: a restored copy derived from this student (expert weights snapped back to the storage
        # grid) run through the same refs-only pipeline; student minus restored names the later streams and
        # the capability inside a teacher.  Added to u with one constant weight.
        d = z1 - P1.table('rb_' + s, 'loto', True) / sd1
        out_rb = dict(d_rb=d, u_norb=u.copy())
        u = u + W_RB * d
        u = u * (out_rb['u_norb'].std() / u.std())          # keep the scale of u so one logistic serves all families
        df = f'{P}/results/ThinkWeight/dose_{s}.json'
        if os.path.exists(df):
            out_rb['energy'] = float(json.load(open(df))['energy_total'])
    # style neighbours: of the two terse teachers large / inkling, the weaker column is charged KAPPA times its
    # deficit to the stronger one (a 4-capability large stream lifts inkling text and vice versa).
    u_raw = u.copy(); cm = u.max(0); jl, ji = TEACHERS.index('large'), TEACHERS.index('inkling')
    for j, k in ((jl, ji), (ji, jl)):
        u[:, j] -= KAPPA * max(0.0, cm[k] - cm[j])
    # capability profile inside a teacher column: the column keeps its maximum (teacher evidence) and takes its
    # shape over the four capabilities from the refs-only z of the first ALLOC_WIN characters, which resolves the
    # capability better (11 of 15 partial columns vs 9 of 15 on public); gpt-oss adds the restored-copy term.
    Pw = _panels(sib)[2]['Pw']
    if 'sdw' not in _panels(sib)[2]:
        _panels(sib)[2]['sdw'] = _shrunk_sd(Pw.null('loto', True))
    cap_profile = Pw.table(s, 'loto', True) / _panels(sib)[2]['sdw']
    if 'd_rb' in out_rb:
        cap_profile = cap_profile + W_RB * out_rb['d_rb']
    if ALLOC_G:      # off in the headline: it lowers the cells of a teacher trained on all four capabilities
        u = u.max(0, keepdims=True) - ALLOC_G * (cap_profile.max(0, keepdims=True) - cap_profile)
    g, ab, am = trainedness(P2, s)
    O = est.placebo_table(P1, s, True, LAM)
    return dict(z1=z1, z2=z2, u=u, t1=T1, t2=T2, trained=g, a_beam=ab, a_mav=am, has_placebo=C is not None,
                rms_z1=float(np.sqrt((z1 ** 2).mean())), u_raw=u_raw, cap_profile=cap_profile, **out_rb,
                placebo=None if O is None else {o: O[:, k].tolist() for k, o in enumerate(P1.oth)})


def prob(f, const=None):
    c = const or CONST
    p = 1 / (1 + np.exp(-(c['A'] + c['B'] * f['u'])))
    # trained-at-all gate: RMS of the refs-only z table (1.70 / 1.76 on the two untouched public students,
    # 2.65-5.16 on the seven trained ones); an untouched model looks like one more unrelated reference.
    gate = 1 / (1 + np.exp(-(f['rms_z1'] - c['G0']) / c['GS']))
    p = p * gate
    if 'energy' in f:
        # gpt-oss weight lane: recovered residual energy per keyed stream on the public students (237.5 / 3);
        # below 1.5 stream-equivalents only the strongest teacher column is kept (no hidden teacher possible).
        n = f['energy'] / E_PER_STREAM
        g2 = 1 / (1 + np.exp(-(n - 1.5) / 0.25))
        top = np.nanargmax(f['u'].max(0))
        keep = np.zeros(p.shape[1], bool); keep[top] = True
        p = np.where(keep[None, :], p, p * g2)
    return p


def cell_scores(student_id, sib=()):
    """4x8 probabilities (rows reasoning, math, IF, agentic; cols large, beam, inkling, muse, ergo, maverick,
    large3, nemotron) that this student was trained on that teacher's text for that capability."""
    return prob(features(student_id[:6] if len(student_id) > 9 else student_id, sib))


if __name__ == '__main__':
    np.set_printoptions(linewidth=200, precision=2, suppress=True)
    for s in sys.argv[1:]:
        f = features(s); print(s, 'trained', round(f['trained'], 3), 'placebo', f['has_placebo']); print(show(f['u'], key(s))); print(show(prob(f), key(s)))
