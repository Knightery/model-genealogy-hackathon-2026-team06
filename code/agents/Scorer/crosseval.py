"""Expected private score of submission A if posterior B were true (ratio-of-expectations approximation).
usage: crosseval.py SUB1.json [SUB2.json ...] --post POST1.json [POST2.json ...]"""
import argparse
import json
import pathlib
import sys

P = pathlib.Path('/home/ubuntu/studies/weight-genealogy-20261205')
sys.path.insert(0, str(P / 'scripts'))
sys.path.insert(0, str(P / 'agents/Scorer'))
import make_submission as ms  # noqa: E402
import scoremodel as sm  # noqa: E402


def expected(sub, post):
    prv = [s for s in ms.STUDENTS if ms.STUDENTS[s]['split'] == 'private']
    el, zl = {}, {}
    for s in prv:
        entry = post.get(s, {})
        cells_sub = sm.expand(sub.get(s, {}), ms.STUDENTS[s]['teachers'])
        u = entry.get('_union', {})
        a = b = 0.0
        for t in ms.STUDENTS[s]['teachers']:
            cells = [entry.get(c, {}).get(t, {}) for c in ms.CAPS]
            m = [float(c.get('p', 0.0)) for c in cells]
            q = max(float(u.get(t, 0.0)), max(m))
            nodes = [ms.dose_nodes(c) for c in cells]
            vals = []
            for c, n in zip(ms.CAPS, nodes):
                p, cdf = sm.cell_view(cells_sub.get((c, t)))
                vals.append((p, ms.e_rps(cdf, n)))
            a += ms.block_loss(vals, m, q, nodes)
            b += ms.block_loss([(0.0, ms.e_rps(None, n)) for n in nodes], m, q, nodes)
        el[s], zl[s] = a, b
    return sm.split_score(el, zl, sm.weights(prv, ms.group_of))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('subs', nargs='+')
    ap.add_argument('--post', nargs='+', required=True)
    a = ap.parse_args()
    posts = {pathlib.Path(p).stem: json.loads(pathlib.Path(p).read_text()) for p in a.post}
    posts = {k: {ms.resolve(s): v for s, v in d.items()} for k, d in posts.items()}
    print('submission \\ truth-posterior: ' + ' | '.join(posts))
    for sp in a.subs:
        sub = json.loads(pathlib.Path(sp).read_text())
        print(pathlib.Path(sp).stem, ' | '.join(f'{expected(sub, d):.2f}' for d in posts.values()))
