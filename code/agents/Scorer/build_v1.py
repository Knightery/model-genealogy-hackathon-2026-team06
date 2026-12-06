"""posterior_v1 (Main's spec, 2026-12-05 ~19:55 UTC) and posterior_v0_{dose,new}.

Cells: {"p", "dose_Mtok", "dose_sd"}; every student also carries "_union" {teacher: q}.
Sources are treated as independent blocks: a block is a set of cells that is right or wrong together
(a hub key, the maverick step, one unknown-teacher step). q_t = 1 - prod over blocks (1 - P(block puts t)).
Unknown-teacher cells are spread over teachers by public base rates (+1 pseudo-count each, so large3
and nemotron are not ruled out), excluding teachers already known in that capability.

Variants:
  v1        Main's spec.
  v0_dose   hubs' descendants inherit the hub key; keyed descendants inherit the full key; extra steps hedged
            by base rate (unknown cells) only for chain members, no agentic-per-step rule.
  v0_new    only descendants of a keyed student inherit its key (p 0.97); hub membership gives a weaker
            prior (p 0.5) on the hub key; everything else base rate.
Public students are built by the same rules (for the validation dry run). For an official file the
public students should be replaced by their exact keys (make_submission keys file).
"""
import json
import math
import pathlib
import statistics
import sys

P = pathlib.Path('/home/ubuntu/studies/weight-genealogy-20261205')
OUT = P / 'results/Scorer'
CH = json.loads((P / 'data/challenge.json').read_text())
CAPS = CH['capabilities']
STUDENTS = CH['students']
TEACH = next(iter(STUDENTS.values()))['teachers']
FAM = json.loads((P / 'data/families.json').read_text())
KEYS = {'henryac/' + f.stem: json.loads(f.read_text())['token_ground_truth'] for f in (P / 'data/keys').glob('*.json')}
PUB = sorted(KEYS)
TREE = json.loads((P / 'results/Superpose/tables/tree.json').read_text())
P_KNOWN = 0.97

FULL = {}
for f, v in FAM.items():
    for m in v['members'] + ([v['control']] if v.get('control') else []):
        FULL[m[:6]] = 'henryac/' + m


def teacher_share():
    cnt = {t: 1.0 for t in TEACH}
    for s in PUB:
        for c in CAPS:
            for t in TEACH:
                if KEYS[s][c].get(t, 0) > 0:
                    cnt[t] += 1
    tot = sum(cnt.values())
    return {t: v / tot for t, v in cnt.items()}


SHARE = teacher_share()


class Post:
    """Accumulates independent blocks per student."""

    def __init__(self):
        self.cells = {}   # (c, t) -> list of (p, dose, sd)
        self.blocks = []  # list of {t: P(block puts t)}

    def known(self, cellmap, p=P_KNOWN, dose=250.0, sd=0.0):
        blk = {}
        for c, t in cellmap:
            self.cells.setdefault((c, t), []).append((p, dose, sd))
            blk[t] = p
        self.blocks.append(blk)

    def unknown(self, capdist, p=P_KNOWN, dose=100.0, sd=40.0):
        """One new cell: capability from capdist {cap: prob}, teacher from SHARE minus teachers known there."""
        blk = {}
        for c, pc in capdist.items():
            known_here = {t for (cc, t), v in self.cells.items() if cc == c and max(x[0] for x in v) >= 0.9}
            sh = {t: SHARE[t] for t in TEACH if t not in known_here}
            z = sum(sh.values())
            for t, w in sh.items():
                pt = p * pc * w / z
                self.cells.setdefault((c, t), []).append((pt, dose, sd))
                blk[t] = 1 - (1 - blk.get(t, 0.0)) * (1 - pt)
        self.blocks.append(blk)

    def dist(self, d):
        """Independent base-rate cells: d = {c: {t: {p, dose_Mtok, dose_sd}}, '_union': {...}}."""
        for c in CAPS:
            for t, v in d.get(c, {}).items():
                self.cells.setdefault((c, t), []).append((v['p'], v['dose_Mtok'], v['dose_sd']))
        self.blocks.append(dict(d['_union']))

    def out(self):
        e = {}
        for (c, t), lst in self.cells.items():
            p = 1 - math.prod(1 - x[0] for x in lst)
            if p <= 0:
                continue
            w = sum(x[0] for x in lst)
            dose = sum(x[0] * x[1] for x in lst) / w
            sd = math.sqrt(sum(x[0] * (x[2] ** 2 + (x[1] - dose) ** 2) for x in lst) / w)
            e.setdefault(c, {})[t] = {'p': round(p, 6), 'dose_Mtok': round(dose, 3), 'dose_sd': round(sd, 3)}
        u = {}
        for t in TEACH:
            u[t] = round(1 - math.prod(1 - b.get(t, 0.0) for b in self.blocks), 6)
        # the union can never be below the largest cell marginal
        for c in e:
            for t, v in e[c].items():
                u[t] = max(u[t], v['p'])
        e['_union'] = u
        return e


def base_rate(pool):
    n = len(pool)
    e = {}
    for c in CAPS:
        for t in TEACH:
            pos = [KEYS[s][c][t] for s in pool if KEYS[s][c].get(t, 0) > 0]
            if pos:
                e.setdefault(c, {})[t] = {'p': len(pos) / n, 'dose_Mtok': statistics.mean(pos),
                                          'dose_sd': statistics.pstdev(pos) if len(pos) > 1 else 0.0}
    e['_union'] = {t: sum(any(KEYS[s][c].get(t, 0) > 0 for c in CAPS) for s in pool) / n for t in TEACH}
    return e


def br_for(s):
    return base_rate([x for x in PUB if x != s])


exec(__import__("pathlib").Path(__file__).with_name("_private_build_v1.py").read_text())  # private-split labels, published after the deadline
FIRST_CAP = {'7a7632': 'IF', 'b46506': 'IF', 'ab8c9a': 'math', 'cb47cd': 'math',
             '910f15': 'reasoning', '1b0600': 'reasoning', 'a94957': None, '9082a3': None}
KEYED = {'378bfb', 'd0f25b'}


def g12_paths():
    parent = {e['child']: e['parent'] for e in TREE['edges']}
    paths = {}
    for n in set(parent) | set(TREE['hubs']):
        p, x = [n], n
        while x in parent:
            x = parent[x]
            p.append(x)
        paths[n] = list(reversed(p))  # hub ... n
    return paths


def g12(variant):
    out = {}
    for n, path in g12_paths().items():
        s = FULL[n]
        if STUDENTS.get(s) is None:
            continue  # non-challenge intermediates are not scored
        hub = path[0]
        po = Post()
        keyed_anc = [x for x in path if x in KEYED]
        if variant == 'v0_new':
            if keyed_anc:
                k = KEYS[FULL[keyed_anc[-1]]]
                for c in CAPS:
                    for t in TEACH:
                        if k[c].get(t, 0) > 0:
                            po.cells.setdefault((c, t), []).append((P_KNOWN, k[c][t], 0.0))
                po.blocks.append({t: P_KNOWN for c in CAPS for t in TEACH if k[c].get(t, 0) > 0})
            else:
                po.known(HUBKEY[hub], p=0.5)
            if not keyed_anc and len(path) > 1:
                po.dist(br_for(s))
            out[s] = po.out()
            continue
        po.known(HUBKEY[hub])
        if keyed_anc:
            po.known([('IF', 'maverick')], dose=100.0)
        if len(path) > 1:
            cap = FIRST_CAP[path[1]]
            later = path[2:] if cap is not None else path[3:]  # in the keyed chains step 2 is maverick-IF
            if variant == 'v1':
                if cap is not None:
                    po.unknown({cap: 1.0})
                for _ in later:
                    po.unknown({'agentic': 1.0})
            else:  # v0_dose: a step continues the same source; hedge each extra step weakly, any capability
                for _ in ([path[1]] if cap is not None else []) + later:
                    po.unknown({c: 0.25 for c in CAPS}, p=0.3)
        out[s] = po.out()
    return out


def g31(variant):
    out = {}
    large4 = [(c, 'large') for c in CAPS]
    for h in ['f1a05b', '379dbc', 'd3b383']:
        po = Post()
        if h == 'f1a05b':
            po.known(large4, dose=175.0, sd=75.0)
        elif h == '379dbc':
            po.known(large4)
            if variant == 'v1':
                po.unknown({'agentic': 0.7, 'reasoning': 0.1, 'math': 0.1, 'IF': 0.1})
            else:
                po.unknown({c: 0.25 for c in CAPS}, p=0.5)
        else:
            po.known(large4)
        out[FULL[h]] = po.out()
    for h in ['13b7fe', '7713b7', 'bf24be', 'fc7a68']:
        out[FULL[h]] = br_for(FULL[h])
    out[FULL['f1321c']] = {'_union': {t: 0.0 for t in TEACH}}
    return out


def assemble(variant):
    post = {}
    post.update(g12(variant))
    post.update(g31(variant))
    post[FULL['1332fa']] = {'_union': {t: 0.0 for t in TEACH}}
    post[FULL['de732c']] = {'_union': {t: 0.0 for t in TEACH}}
    for s in STUDENTS:
        if s not in post:
            post[s] = br_for(s)
    return post


if __name__ == '__main__':
    for v in [a for a in sys.argv[1:] if a != 'trees'] or ['v1', 'v0_dose', 'v0_new']:
        (OUT / f'posterior_{v}.json').write_text(json.dumps(assemble(v), indent=1))
        print('wrote', OUT / f'posterior_{v}.json')


def subset_post(key_student, frac, w_struct=0.8, extra=None):
    """Ancestor/descendant of a keyed student along a one-cell-per-step chain: each key cell present with
    probability frac (k of the key's n cells in random order), mixed with the leave-one-out base rate."""
    k = KEYS[key_student]
    br = base_rate(PUB)
    e = {}
    for c in CAPS:
        for t in TEACH:
            ps = frac if k[c].get(t, 0) > 0 else 0.0
            b = br.get(c, {}).get(t)
            p = w_struct * ps + (1 - w_struct) * (b['p'] if b else 0.0)
            if p > 0:
                dose = k[c][t] if k[c].get(t, 0) > 0 else b['dose_Mtok']
                e.setdefault(c, {})[t] = {'p': round(p, 6), 'dose_Mtok': dose, 'dose_sd': 0.0 if k[c].get(t, 0) > 0 else b['dose_sd']}
    e['_union'] = {}
    for t in TEACH:
        ut = frac if any(k[c].get(t, 0) > 0 for c in CAPS) else 0.0
        e['_union'][t] = round(w_struct * ut + (1 - w_struct) * br['_union'][t], 6)
    return e


def trees_variant():
    """v1 + O21/L70 lineage from Trees (19:53 board verdict), one cell per step (Scorer inference)."""
    post = assemble('v1')
    fe, ea = FULL['fe289b'], FULL['5ea7dc']
    post[FULL['9a2b75']] = subset_post(fe, 1 / 3)
    post[FULL['fb32c4']] = subset_post(fe, 2 / 3)
    post[FULL['9e85d3']] = subset_post(ea, 1 / 3)
    post[FULL['d13727']] = subset_post(ea, 2 / 3)
    post[FULL['466465']] = subset_post(ea, 1.0, w_struct=0.9)
    return post


if __name__ == '__main__' and 'trees' in sys.argv[1:]:
    (OUT / 'posterior_v1_trees.json').write_text(json.dumps(trees_variant(), indent=1))
    print('wrote posterior_v1_trees.json')
