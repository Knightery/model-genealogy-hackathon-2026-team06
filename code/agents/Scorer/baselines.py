"""Baseline posteriors: all-zero, public keys (ceiling), base rate from public keys.
Base rate for a public student is leave-one-out (computed from the other 8 public students)."""
import json
import pathlib
import statistics

P = pathlib.Path('/home/ubuntu/studies/weight-genealogy-20261205')
OUT = P / 'results/Scorer'
CH = json.loads((P / 'data/challenge.json').read_text())
CAPS = CH['capabilities']
STUDENTS = CH['students']
TEACH = next(iter(STUDENTS.values()))['teachers']
KEYS = {'henryac/' + f.stem: json.loads(f.read_text())['token_ground_truth'] for f in (P / 'data/keys').glob('*.json')}


def key_posterior(s):
    k = KEYS[s]
    e = {c: {t: {'p': 1.0, 'dose_Mtok': k[c][t], 'dose_sd': 0.0} for t in TEACH if k[c].get(t, 0) > 0} for c in CAPS}
    e = {c: v for c, v in e.items() if v}
    e['_union'] = {t: float(any(k[c].get(t, 0) > 0 for c in CAPS)) for t in TEACH}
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


def main():
    pub = sorted(KEYS)
    (OUT / 'posterior_allzero.json').write_text('{}')
    (OUT / 'posterior_keys_public.json').write_text(json.dumps({s: key_posterior(s) for s in pub}, indent=1))
    br = {}
    for s in STUDENTS:
        pool = [x for x in pub if x != s]
        br[s] = base_rate(pool)
    (OUT / 'posterior_baserate.json').write_text(json.dumps(br, indent=1))


if __name__ == '__main__':
    main()
