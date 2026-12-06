"""Inferred per-student loss of the hackathon scorer (from dry runs, see FINDINGS.md).

loss(student) = 0.5 * mean_t (P_t - Y_t)^2                    teacher presence, 8 teachers
              + 0.3 * mean_{c,t} (p_ct - y_ct)^2              cell presence, 32 cells
              + 0.2 * sum_{c,t: y_ct>0} RPS_ct / (32 * 9)     dose, ranked over 9 log2 edges
P_t = max_c p_ct. A probability cell has p = value and dose CDF = DEFAULT_DOSE (fixed reference).
An amount cell {mean, variance} has p = Phi(mean/sd) (p = 1 if variance = 0 and mean > 0;
mean <= 0 means omitted); its dose CDF is Normal(mean, variance); default variance is 625.
RPS_ct = sum_e (F_pred(e) - 1[y <= e])^2 over edges e = 6.25 * 2^k, k = 0..8.
"""
import math

EDGES = [6.25 * 2 ** k for k in range(9)]
W_T, W_C, W_A = 0.5, 0.3, 0.2
N_T, N_C, N_E = 8, 32, 9
DEFAULT_VAR = 625.0
# CDF of the fixed reference dose distribution that a probability-only cell gets, at EDGES.
# Identified from the RPS of probability-only true cells at doses 50, 96.2, 100, 250
# (0.8501, 0.4363, 0.4363, 0.9361 edge units): F(50) = 0.2931, F(100) = 0.4390, F(200) = 0.8110.
# F below 50 (taken as 0) and above 200 (taken as 1) are NOT identified by public doses.
DEFAULT_F = [0.0, 0.0, 0.0, 0.2931, 0.4390, 0.8110, 1.0, 1.0, 1.0]
CAPS = ['reasoning', 'math', 'IF', 'agentic']


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def default_rps(y):
    return sum((f - (1.0 if y <= e else 0.0)) ** 2 for f, e in zip(DEFAULT_F, EDGES))


def cell_view(v):
    """-> (p, dose_cdf or None). dose_cdf None means the probability-only default."""
    if v is None:
        return 0.0, None
    if isinstance(v, (int, float)):
        return float(v), None
    m = float(v['mean'])
    var = float(v.get('variance', DEFAULT_VAR))
    if m <= 0:
        return 0.0, None
    if var <= 0:
        return 1.0, (lambda e, m=m: 1.0 if m <= e else 0.0)
    sd = math.sqrt(var)
    z0 = Phi(-m / sd)
    return Phi(m / sd), (lambda e, m=m, sd=sd, z0=z0: (Phi((e - m) / sd) - z0) / (1 - z0))


def rps(cdf, y):
    if cdf is None:
        return default_rps(y)
    return sum((cdf(e) - (1.0 if y <= e else 0.0)) ** 2 for e in EDGES)


def expand(pred, teachers):
    """Submission entry for one student -> {(cap, teacher): value}; teacher-wide shorthand fills 4 caps."""
    out = {}
    for k, v in pred.items():
        if k in teachers:
            for c in CAPS:
                out[(c, k)] = v
    for c in CAPS:
        for t, v in pred.get(c, {}).items():
            out[(c, t)] = v
    return out


def student_loss(pred, truth, teachers):
    """pred: submission entry; truth: {cap: {teacher: Mtok}}."""
    cells = expand(pred, teachers)
    lt = lc = la = 0.0
    for t in teachers:
        ps = []
        for c in CAPS:
            y = truth[c].get(t, 0.0)
            p, cdf = cell_view(cells.get((c, t)))
            ps.append(p)
            lc += (p - (1.0 if y > 0 else 0.0)) ** 2
            if y > 0:
                la += rps(cdf, y)
        Y = 1.0 if any(truth[c].get(t, 0.0) > 0 for c in CAPS) else 0.0
        lt += (max(ps) - Y) ** 2
    return W_T * lt / N_T + W_C * lc / (N_T * 4) + W_A * la / (N_T * 4 * N_E)


def display_map(L, R, Lmax=1.0):
    """Per-student displayed score given the set anchor R (piecewise linear, 50 at L = R)."""
    return 100 - 50 * L / R if L <= R else 50 - 50 * (L - R) / (Lmax - R)


# Split aggregation: every base-vendor group gets an equal share, split equally among its students.
# Measured on the public split (gemma = G12 + G31, gpt-oss, llama); A9 as its own group is assumed.
FAMILY_GROUP = {'G12': 'gemma', 'G31': 'gemma', 'O21': 'gptoss', 'L70': 'llama', 'A9': 'apertus'}


def weights(students, group_of):
    groups = {}
    for s in students:
        groups.setdefault(group_of(s), []).append(s)
    return {s: 1.0 / len(groups) / len(groups[group_of(s)]) for s in students}


def split_score(losses, losses0, w):
    """losses, losses0 (all-zero losses), w: dicts keyed by student. Returns the split score."""
    lw = sum(w[s] * losses[s] for s in w)
    R = sum(w[s] * losses0[s] for s in w)
    if R <= 0:
        return 100.0 * (1.0 - lw)
    return display_map(lw, R)
