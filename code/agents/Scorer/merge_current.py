"""results/Scorer/posterior_current.json = best current posterior, merged from lanes.

Order (later overrides earlier, per family):
  1. posterior_v1.json (Main's 19:55 spec; base rates where nothing better exists)
  2. G12 from TheoryDecode (lane owner): g12_student_posterior.json cells + g12_teacher_union.json unions
  3. further lane posteriors as they appear (Trees, Lexicon, CrossVocab, Main family posteriors):
     any JSON in the posterior format announced on the board can be listed in EXTRA below.
Disagreements on the students that changed source are written to posterior_current_diff.json
(cells where |p_new - p_old| > 0.2), not averaged.
"""
import json
import pathlib

P = pathlib.Path('/home/ubuntu/studies/weight-genealogy-20261205')
R = P / 'results'
EXTRA = []  # (label, path) of announced family posteriors, applied in order


def load(p):
    return json.loads(pathlib.Path(p).read_text())


def cells(e):
    return {(c, t): v['p'] for c, d in e.items() if c != '_union' for t, v in d.items()}


def main():
    cur = load(R / 'Scorer/posterior_v1.json')
    source = {s: 'Scorer.v1(Main spec)' for s in cur}
    diffs = {}

    def apply(label, post, union=None):
        for s, e in post.items():
            e = {c: d for c, d in e.items() if c in ('reasoning', 'math', 'IF', 'agentic', '_union')}
            if union and s in union:
                e['_union'] = union[s]
            old, new = cells(cur.get(s, {})), cells(e)
            d = {f'{c}/{t}': [round(old.get((c, t), 0.0), 3), round(new.get((c, t), 0.0), 3)]
                 for (c, t) in set(old) | set(new) if abs(old.get((c, t), 0.0) - new.get((c, t), 0.0)) > 0.2}
            if d:
                diffs.setdefault(s, {})[f'{source.get(s)} -> {label}'] = d
            cur[s] = e
            source[s] = label

    td = R / 'TheoryDecode/g12_student_posterior.json'
    if td.exists():
        apply('TheoryDecode.g12', load(td), load(R / 'TheoryDecode/g12_teacher_union.json'))
    for label, path in EXTRA:
        apply(label, load(path))
    (R / 'Scorer/posterior_current.json').write_text(json.dumps(cur, indent=1))
    (R / 'Scorer/posterior_current_diff.json').write_text(json.dumps({'source': source, 'disagreements': diffs}, indent=1))
    print('students', len(cur), 'sources', sorted(set(source.values())), 'students with disagreements', len(diffs))


if __name__ == '__main__':
    main()
