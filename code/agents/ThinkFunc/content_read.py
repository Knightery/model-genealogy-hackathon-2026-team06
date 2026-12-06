#!/usr/bin/env python
"""Canonical final-answer features for one student and its teacher panel (no other students, no keys).
Usage: content_read.py --student ID. strict_check.py handles the optional per-target keyed evaluation.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import json, re, glob, collections
from fractions import Fraction
import numpy as np
from scipy.optimize import minimize

P = '/home/ubuntu/studies/weight-genealogy-20261205'
OUT = f'{P}/agents/ThinkFunc/content_results.json'
TEACHERS = ['large', 'beam', 'inkling', 'muse', 'ergo', 'maverick', 'large3', 'nemotron']   # T=8, llama405 unscored
CAPS = ['reasoning', 'math', 'IF', 'agentic']
PUBLIC = ['378bfb', 'd0f25b', '1332fa', 'f1321c', '5ea7dc', '397bf0', 'fe289b', 'fc7a68', 'd3b383']
KIND = {'reasoning-arc': 'mcq', 'reasoning-csqa': 'mcq', 'reasoning-boolq': 'bool', 'math-gsm8k': 'num', 'math-hmath': 'expr'}

# Fixed before any score was compared with a key; nothing below is tuned on keys.
PRESPEC = dict(
    answer_text='content; if content is empty, reasoning with the strict rules only (boxed / answer phrase)',
    strict_rules=['boxed', 'phrase', 'lead', 'hash'], weak_rules=['bold', 'opttext', 'sent', 'lastnum'],
    min_panel=4,            # teachers with an extracted answer needed for a prompt to count
    disagreement='at least 2 distinct canonical answers among extracted teachers',
    stat='z_shr = (O - E) / sqrt(V + 1) over disagreement prompts; O observed matches with teacher t, '
         'E and V from the same-student null P(answer) ~ exp(beta*panel_share), off-panel ~ exp(alpha_subtask)',
    call='exact Poisson-binomial upper tail p <= 0.05/8 and O - E >= 2',
    alpha=0.05 / 8, min_excess=2.0,
    no_evidence='V < 1.0 (fewer than about four informative prompts): cell is unpowered, not negative',
    min_info=1.0, ridge=0.01, seed=20261205, boot=2000,
    unadjusted='same prompt, same capability: exact match with the keyed teacher vs exact match with the other '
               'extracted teachers; exact within-prompt permutation p (which teacher is the keyed one)',
)

sub = lambda pid: pid.rsplit('-', 1)[0]

# ----------------------------------------------------------------------------- extraction
# Rule order is fixed per answer type; the first rule that fires wins. STRICT rules read an explicit
# final-answer marker; WEAK rules infer the answer from layout and are dropped in the strict sensitivity run.
STRICT = {'boxed', 'hash', 'phrase', 'lead'}
NUM = r'(?<![\w)\]}.])-?\\?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
PHRASE = r'(?i)\banswer\b[^.\n]{0,30}?(?:\bis\b|:)'
CODA = r'(?im)^[\s>*_(#]*(?:(?:note|remark|check|verification)\s*[:*]|alternatively,|if you (?:instead )?mean)'
MATH = r'(?s)\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|\$([^$]+)\$'


def unwrap(s):
    """Visible answer text: strip tool-channel prefixes; a bare JSON tool call is not an answer."""
    s = s.strip().replace('{,}', ',')
    if s.startswith(('to=', '{')):
        m = re.search(r'"(?:final|content|answer|text|message|reply|response)"\s*:\s*"(.*?)"\s*\}', s, re.S)
        if m:
            return m.group(1).replace('\\n', '\n').replace('\\"', '"').strip()
        s = re.sub(r'^to=\S+(?:\s+with)?\s*', '', s).strip()
        if s.startswith('{'):
            return ''
    return s


def main_part(s):
    """Text before a trailing note / check / alternative-reading block."""
    m = re.search(CODA, s)
    return s[:m.start()].rstrip() if m and m.start() > 0 else s


def boxed(s):
    """Contents of every \\boxed{...}, braces balanced."""
    out = []
    for m in re.finditer(r'\\boxed\s*\{', s):
        d, i = 1, m.end()
        while i < len(s) and d:
            d += (s[i] == '{') - (s[i] == '}')
            i += 1
        if not d:
            out.append(s[m.end():i - 1])
    return out


def num(x):
    """Canonical number (reduced fraction string) or None."""
    x = re.sub(r'\\text\{[^}]*\}|\\[!,;: ]|\\\$|[$%\s]|\\%|\^\\circ|\^\{\\circ\}', '', x).rstrip('.')
    if ',' in x and not re.fullmatch(r'-?\d{1,3}(?:,\d{3})+(?:\.\d+)?', x):
        return None
    x = x.replace(',', '')
    m = re.fullmatch(r'(-?)\\[dt]?frac(?:\{(-?\d+)\}|(\d))(?:\{(\d+)\}|(\d))', x) or re.fullmatch(r'()(-?\d+)()/(\d+)()', x)
    try:
        if m:
            f = Fraction(int(m.group(2) or m.group(3)), int(m.group(4) or m.group(5)))
            return str(-f if m.group(1) else f)
        return str(Fraction(x))
    except (ValueError, ZeroDivisionError):
        return None


def nums(s):
    return [n for n in (num(t) for t in re.findall(NUM, s)) if n is not None]


def expr(x):
    """Canonical LaTeX answer string (number when it is one)."""
    x = x.split('=')[-1].strip().strip('$').strip()
    if num(x) is not None:
        return num(x)
    t = re.sub(r'\\text\{[^}]*\}', '', x)
    x = t if re.sub(r'[\s.]', '', t) else re.sub(r'\\text\{([^}]*)\}', r'\1', x)
    x = re.sub(r'\\left|\\right|\\[!,;: ]|\\q?quad|\\displaystyle|\\\$|\\%|\^\\circ|\^\{\\circ\}|\s', '', x)
    x = re.sub(r'\\[dt]frac', r'\\frac', x).rstrip('.').lower()
    return num(x) or x or None


def pick_num(seg):
    """Number stated by a short span: the result if it holds an equation, else its only number."""
    n = nums(seg)
    return n[-1] if n and ('=' in seg or len(set(n)) == 1) else None


def pick_expr(seg):
    """Answer stated by a short span: last math chunk, right-hand side, unit and prose stripped."""
    seg = seg.replace('**', '').strip()
    ch = re.findall(MATH, seg)
    if ch:
        seg = next(c for c in ch[-1] if c)
    seg = re.split(r'=|\\approx|\\implies|\\Rightarrow|\\iff', seg)[-1].strip()
    unit = r'(?:\\?%|°|\^\\circ)?(?:(?:\s|\\[,; ]|\\text\{|\{\\rm|\\mathrm\{)+[A-Za-z\\{}\s;,.°/-]*)?\.?'
    m = re.fullmatch('(' + NUM + ')' + unit, seg)
    if m:
        return num(m.group(1))
    if re.search(r'[A-Za-z]{3,}', re.sub(r'\\[a-zA-Z]+', '', seg)):
        n = set(nums(seg))
        return n.pop() if len(n) == 1 else None
    return expr(seg)


def by_bold(s, pick):
    """Answer from bold spans (headings skipped): the only value; else the one the text ends on; else the mode."""
    v = []
    for m in re.finditer(r'\*\*(.+?)\*\*', s):
        t = m.group(1)
        if re.match(r'(?i)\s*(?:step\b|\d+[.):]\s*[A-Za-z])', t) or t.rstrip().endswith(':'):
            continue
        a = pick(t)
        if a is not None:
            v.append(a)
    if not v:
        return None
    c = collections.Counter(v).most_common()
    if len(c) == 1:
        return v[0]
    tail = nums(s)[-1:]
    if tail and tail[0] in v:
        return tail[0]
    return c[0][0] if c[0][1] > c[1][1] else None


def by_echo(s):
    """Arithmetic layout: the text ends on the result of its last equation, or the opening line states it."""
    n, eq = nums(s), re.findall(r'=\s*(?:\\mathbf\{|\*\*)?\s*(' + NUM + ')', s)
    if not n:
        return None, None
    first = set(nums(s.split('\n', 1)[0]))
    last_eq = num(eq[-1]) if eq else None
    if len(first) == 1 and first & {n[-1], last_eq}:
        return first.pop(), 'echo'
    if last_eq is not None and last_eq == n[-1]:
        return last_eq, 'lasteq'
    return None, None


def ext_mcq(s, fallback, row):
    for b in reversed(boxed(s)):
        m = re.match(r'(?:\\text\{)?\s*\(?([A-E])\b', b)
        if m:
            return m.group(1), 'boxed'
    after = r'(?=\s*(?:[.):,*]|$|\n))'
    m = re.findall(r'(?i:\b(?:answer|option|choice)\b[^.\n]{0,30}?(?:\bis\b|:|\n))[\s*("]*([A-E])' + after, s)
    m = m or re.findall(r'\*\*\(?([A-E])\)?\*\*\s+is\s+(?:the\s+)?(?:correct|best|most|right)', s)
    if m:
        return m[-1], 'phrase'
    if fallback:
        return None, None
    m = re.match(r'[\s*#(>"]*([A-E])(?:[.):]\s|\*\*|\s*$)', s)
    if m:
        return m.group(1), 'lead'
    b = set(re.findall(r'\*\*\(?([A-E])[.):*]', s))
    if len(b) == 1:
        return b.pop(), 'bold'
    norm = lambda z: re.sub(r'[^a-z0-9 ]', '', z.lower())
    hit = [k for k, v in re.findall(r'^\s*([A-E])[.)]\s*(.+?)\s*$', row['user'], re.M) if norm(v) and norm(v) in norm(s)]
    return (hit[0], 'opttext') if len(hit) == 1 else (None, None)


def ext_bool(s, fallback, row):
    yn = lambda w: {'yes': 'yes', 'true': 'yes', 'no': 'no', 'false': 'no'}[w.lower()]
    W = r'(yes|no|true|false)\b'
    for b in reversed(boxed(s)):
        m = re.match(r'(?i)(?:\\text\{)?\s*' + W, b)
        if m:
            return yn(m.group(1)), 'boxed'
    m = re.findall(PHRASE + r'[\s*"]*(?i:' + W + ')', s)
    if m:
        return yn(m[-1]), 'phrase'
    if fallback:
        return None, None
    m = re.match(r'(?i)[\s*#>"]*' + W, s)
    if m:
        return yn(m.group(1)), 'lead'
    b = {yn(w) for w in re.findall(r'(?i)\*\*\s*' + W, s)}
    if len(b) == 1:
        return b.pop(), 'bold'
    b = {yn(w) for w in re.findall(r'(?:^|[.!?:]\s+|\n)[\s*"]*(Yes|No)\b(?=[,.:;\s—–-])', s)}
    b |= {yn(w) for w in re.findall(r'(?i)(?:,|\bthat|\bso|\btext|\bpassage)\s+(yes|no)\b\s*[,.]', s)}
    return (b.pop(), 'sent') if len(b) == 1 else (None, None)


def ext_num(s, fallback, row):
    for b in reversed(boxed(s)):
        n = num(b) or pick_num(b)
        if n is not None:
            return n, 'boxed'
    m = re.findall(r'####\s*(' + NUM + ')', s)
    if m:
        return num(m[-1]), 'hash'
    m = re.findall(PHRASE + r'[^\d\n-]{0,20}?(' + NUM + r')([^\n]*)', s)
    if m:
        return (nums(m[-1][1])[-1] if '=' in m[-1][1] and nums(m[-1][1]) else num(m[-1][0])), 'phrase'
    if fallback or row['finish'] == 'length':
        return None, None
    s = main_part(s)
    b = by_bold(s, pick_num)
    return (b, 'bold') if b is not None else by_echo(s)


WORDS = lambda z: re.search(r'[A-Za-z]{3,}', re.sub(r'\\[a-zA-Z]+', '', z.replace('**', '')))


def ext_expr(s, fallback, row):
    b = boxed(s)
    tail = boxed(s.rstrip().rsplit('\n', 1)[-1])
    if len(tail) > 1:                       # a list answer boxed item by item
        b = [','.join(tail)]
    if b and expr(b[-1]):
        return expr(b[-1]), 'boxed'
    if fallback or row['finish'] == 'length':
        return None, None
    s = main_part(s)
    m = re.search(r'(?is).*\banswer\b[\s:*#_]*(.{1,80}?)\s*$', s)
    if m and not WORDS(re.sub(MATH, '', m.group(1))) and pick_expr(m.group(1)) is not None:
        return pick_expr(m.group(1)), 'phrase'
    a = by_bold(s, pick_expr)
    if a is not None:
        return a, 'bold'
    disp = [d for d in re.finditer(r'(?s)\$\$(.+?)\$\$|\\\[(.+?)\\\]', s)]
    last = s.rstrip().rsplit('\n', 1)[-1]
    if disp and disp[-1].end() == len(s.rstrip()):
        last = disp[-1].group(0)
    if len(last) <= 80 and '|' not in last and not WORDS(last) and pick_expr(last):
        return pick_expr(last), 'bare'
    return None, None


EXT = {'mcq': ext_mcq, 'bool': ext_bool, 'num': ext_num, 'expr': ext_expr}


def extract(row):
    """(canonical answer or None, rule, text used). Empty content falls back to reasoning, marker rules only."""
    k = KIND[sub(row['prompt_id'])]
    if row['content'].strip():
        a, r = EXT[k](unwrap(row['content']), False, row)
        return a, r, 'content'
    if row['reasoning'].strip():
        a, r = EXT[k](row['reasoning'], True, row)
        return a, r, 'reasoning'
    return None, None, 'empty'


# ----------------------------------------------------------------------------- data

def fwd_split(text):
    """Raw decoded sample -> (reasoning, answer); channel grammar of agents/FwdGain/classify.py::split."""
    m = re.match(r'\s*(?:<\|channel>thought\n?)+(.*?)(?:<channel\|>(.*)|$)', text, re.S)
    if m:
        return m.group(1), m.group(2) or ''
    m = re.match(r'\s*<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>(.*)|$)', text, re.S)
    if m:
        return m.group(1), re.sub(r'<\|start\|>assistant|<\|channel\|>(final|commentary)[^<]*|<\|message\|>|<\|constrain\|>',
                                  ' ', m.group(2) or '')
    m = re.match(r'\s*<think>(.*?)(?:</think>(.*)|$)', text, re.S)
    if m:
        return m.group(1), m.group(2) or ''
    return '', re.sub(r'<\|channel\|>final<\|message\|>', '', text)


def load(students):
    """One target only. Discard other packed corpus records without using them."""
    if len(students)!=1:raise ValueError('exactly one student is permitted')
    T, S, src = {t: {} for t in TEACHERS}, {}, {}
    for l in open(f'{P}/results/GLMPOC/corpus_raw.jsonl'):
        r = json.loads(l)
        if r['kind'] == 'teacher' and r['source'] in T:
            T[r['source']][r['prompt_id']] = r
        elif r['kind'] == 'student' and r['source'] in students:
            S.setdefault(r['source'], {})[r['prompt_id']] = r
            src[r['source']] = 'results/GLMPOC/corpus_raw.jsonl'
    ref = T[TEACHERS[0]]
    for s in students:
        f = f'{P}/results/FwdGain/gen_{s}.json'
        if s in S or not os.path.exists(f):
            continue
        S[s], src[s] = {}, f'results/FwdGain/gen_{s}.json (FwdGain channel parser)'
        for o in json.load(open(f)):
            if o['id'] in ref:
                rs, c = fwd_split(o['text'])
                S[s][o['id']] = dict(prompt_id=o['id'], cap=o['cap'], user=ref[o['id']]['user'], system=ref[o['id']]['system'],
                                     reasoning=rs.strip(), content=c.strip(), finish='stop' if o['stopped'] else 'length')
    return T, S, src


def answers(rows, mode):
    """pid -> canonical answer, extraction diagnostics {subtask: {rule or failure: count}}, pid -> rule.
    mode: 'primary' all rules; 'strict' explicit-marker rules only; 'validated' strict plus non-numeric
    math expressions set to NA (equivalent notations cannot be told from disagreement by string);
    'guarded' as primary here, then run() sets lone layout-rule dissents in the panel to NA."""
    out, rl, diag = {}, {}, collections.defaultdict(collections.Counter)
    for pid, r in rows.items():
        if sub(pid) not in KIND:
            continue
        a, rule, text = extract(r)
        if a is not None and mode in ('strict', 'validated') and rule not in STRICT:
            a, rule = None, 'weak_rule_dropped'
        elif a is not None and mode == 'validated' and KIND[sub(pid)] == 'expr' and num(a) is None:
            a, rule = None, 'nonnumeric_notation_NA'
        diag[sub(pid)][rule if a is not None else (rule or f'fail:{text}:{r["finish"]}')] += 1
        if a is not None:
            out[pid], rl[pid] = a, rule
    return out, {k: dict(v) for k, v in diag.items()}, rl


def panel(TA, teachers):
    """pid -> {teacher: answer} for prompts where at least min_panel teachers have an answer."""
    pan = {}
    for pid in set().union(*[TA[t] for t in teachers]):
        d = {t: TA[t][pid] for t in teachers if pid in TA[t]}
        if len(d) >= PRESPEC['min_panel']:
            pan[pid] = d
    return pan

# ----------------------------------------------------------------------------- scoring

def pb_tail(ps, k):
    """Exact P(X >= k) for a sum of independent Bernoulli(ps)."""
    d = np.zeros(len(ps) + 1)
    d[0] = 1.0
    for q in ps:
        d[1:] = d[1:] * (1 - q) + d[:-1] * q
        d[0] *= 1 - q
    return float(min(1.0, d[int(k):].sum()))


def score(SA, pan, teachers, cap):
    """One student, one capability: a row of sufficient counts per teacher. Uses only SA and the panel."""
    pids = sorted(p for p in pan if p.startswith(cap + '-') and p in SA)
    subs = sorted({sub(p) for p in pids})
    feats = [(p, {a: k / len(pan[p]) for a, k in collections.Counter(pan[p].values()).items()}, subs.index(sub(p))) for p in pids]

    def logz(th, sh, j):
        return np.logaddexp.reduce([th[0] * s for s in sh.values()] + [th[1 + j]])

    def nll(th):
        return -sum((th[0] * sh[SA[p]] if SA[p] in sh else th[1 + j]) - logz(th, sh, j) for p, sh, j in feats) \
            + PRESPEC['ridge'] * float(th @ th)

    th = minimize(nll, np.r_[2.0, -np.ones(len(subs))], method='BFGS').x if feats else np.zeros(1)
    inf = [(p, sh, j) for p, sh, j in feats if len(sh) > 1]          # the panel disagrees
    rows = []
    for t in teachers:
        es, O, om, on, nmin, hmin, qs, ids = [], 0, 0, 0, 0, 0, [], []
        for p, sh, j in inf:
            if t not in pan[p]:
                continue
            a, x = pan[p][t], int(SA[p] == pan[p][t])
            oth = [int(SA[p] == b) for u, b in pan[p].items() if u != t]
            es.append(float(np.exp(th[0] * sh[a] - logz(th, sh, j))))
            O, om, on = O + x, om + sum(oth), on + len(oth)
            qs.append((x + sum(oth)) / (1 + len(oth)))
            nmin, hmin = nmin + (sh[a] < 0.5), hmin + (x and sh[a] < 0.5)
            ids.append(p)
        E, V = sum(es), sum(e * (1 - e) for e in es)
        rows.append(dict(
            teacher=t, n_prompts_answered=len(pids), n_informative=len(ids), match=O,
            others_match=om, others_n=on, others_rate=round(om / on, 4) if on else None,
            perm_p=round(pb_tail(qs, O), 5) if ids else None,
            expected=round(E, 3), var=round(V, 3), excess=round(O - E, 3), z_shr=round((O - E) / np.sqrt(V + 1), 3),
            p_adj=round(pb_tail(es, O), 5) if ids else None, n_minority=int(nmin), match_minority=int(hmin),
            prompt_ids=ids, _es=es, _qs=qs))
    order = sorted(rows, key=lambda r: -r['z_shr'])
    for r in rows:
        z = r['z_shr']
        r['rank'] = (sum(q['z_shr'] > z for q in rows) + 1 + sum(q['z_shr'] >= z for q in rows)) / 2
        call = bool(r['n_informative'] and r['p_adj'] <= PRESPEC['alpha'] and r['excess'] >= PRESPEC['min_excess'])
        r['call'] = call
        r['evidence'] = ('no_evidence_unpowered' if r['var'] < PRESPEC['min_info'] else 'positive' if call
                         else 'not_supported' if r['excess'] > 0 else 'negative')
    return rows, dict(beta=round(float(th[0]), 3), alpha_offpanel={s: round(float(a), 3) for s, a in zip(subs, th[1:])},
                      n_fit_prompts=len(feats), n_informative_prompts=len(inf), top=order[0]['teacher'] if order else None)










if __name__ == '__main__':
    import argparse, csv, sys
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--student',required=True,help='one six-hex checkpoint, no key reads');sid=cli.parse_args().student
    if not re.fullmatch('[0-9a-f]{6}',sid):cli.error('student must be a six-hex ID')
    T,S,_=load([sid])
    if sid not in S:cli.error('no default samples for this student')
    teacher_panel=panel({t:answers(T[t],'primary')[0] for t in TEACHERS},TEACHERS)
    sa=answers(S[sid],'primary')[0];w=csv.writer(sys.stdout);w.writerow(['student','cap','teacher','tf_decision_z','tf_decision_n','tf_decision_V'])
    for cap in ('reasoning','math'):
        for r in score(sa,teacher_panel,TEACHERS,cap)[0]:
            V=r['var'];z=round((r['match']-r['expected'])/(1+V)**.5,6) if V>=1 else None
            w.writerow([sid,cap,r['teacher'],z,r['n_informative'],V])
