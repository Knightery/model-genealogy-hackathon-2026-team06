"""Score a submission with the reconstructed hackathon rule against the scorer-verified key (all 43 students)."""
import json, sys
from common import P, TEACHERS, CAPS
import scoremodel as sm

FAM = json.load(open(f'{P}/data/families.json'))
WORLD = json.load(open(f'{P}/results/Main/world_best.json'))


def roster():
    """full id -> (family, split)"""
    out = {}
    for fam, v in FAM.items():
        if not isinstance(v, dict) or 'split' not in v:
            continue
        for sid, sp in v['split'].items():
            out['henryac/' + sid] = (fam, sp)
    return out


def truth(sid):
    k = WORLD[sid]['key']
    return {c: {t: float(d) for t, d in k.get(c, {}).items()} for c in CAPS}


def score(sub):
    R = roster()
    res = {}
    for split in ('public', 'private'):
        S = [s for s, (f, sp) in R.items() if sp == split and s in WORLD]
        w = sm.weights(S, lambda s: sm.FAMILY_GROUP[R[s][0]])
        L = {s: sm.student_loss(sub.get(s, {}), truth(s), TEACHERS) for s in S}
        L0 = {s: sm.student_loss({}, truth(s), TEACHERS) for s in S}
        res[split] = sm.split_score(L, L0, w)
        res[split + '_n'] = len(S)
        fam = {}
        for f in sorted({R[s][0] for s in S}):
            Sf = [s for s in S if R[s][0] == f]
            wf = {s: 1 / len(Sf) for s in Sf}
            fam[f] = round(sm.split_score({s: L[s] for s in Sf}, {s: L0[s] for s in Sf}, wf), 2)
        res[split + '_by_family'] = fam
    return res


def cell_counts(sub, thr=0.5):
    """teacher-level and cell-level hits against truth, all 43 students."""
    R = roster(); tp = fp = fn = ttp = tfp = tfn = 0; exact = 0
    for s in R:
        if s not in WORLD: continue
        tr = truth(s); pr = sub.get(s, {})
        pc = {(c, t) for c in CAPS for t, v in pr.get(c, {}).items() if sm.cell_view(v)[0] >= thr}
        tc = {(c, t) for c in CAPS for t, d in tr[c].items() if d > 0}
        tp += len(pc & tc); fp += len(pc - tc); fn += len(tc - pc)
        pt = {t for c, t in pc}; tt = {t for c, t in tc}
        ttp += len(pt & tt); tfp += len(pt - tt); tfn += len(tt - pt)
        exact += pc == tc
    return dict(cells=dict(tp=tp, fp=fp, fn=fn), teachers=dict(tp=ttp, fp=tfp, fn=tfn), students_exact=exact, n_students=sum(1 for s in R if s in WORLD))


if __name__ == '__main__':
    sub = json.load(open(sys.argv[1]))
    print(json.dumps(score(sub), indent=1)); print(json.dumps(cell_counts(sub)))
