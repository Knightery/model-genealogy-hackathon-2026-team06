"""Permutation null for the capability-marker contrast (Llama): the 240 prompts are split at random into four
pseudo-capabilities of 60 prompts (all teachers and outside models keep their prompt), markers and controls are
rebuilt exactly as for the real capabilities.  usage: llama_null.py <id6> <par.npz> <out.json> [n_perm=20]"""
import sys, json, numpy as np
sys.path.insert(0, '/home/ubuntu/studies/weight-genealogy-20261205/agents/RowKick')
import llama as L
P = '/home/ubuntu/studies/weight-genealogy-20261205'


def prompt_ids():
    t = [json.loads(l) for l in open(f'{P}/results/GLMPOC/corpus_raw.jsonl')]
    pid = [r['prompt_id'] for r in t if r['kind'] == 'teacher']
    pid += [json.loads(l)['prompt_id'] for l in open(f'{P}/results/GLMPOC/corpus_extra_other.jsonl')]
    return np.array(pid)


if __name__ == '__main__':
    id6, par, out = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    pid = prompt_ids(); up = np.unique(pid); rng = np.random.default_rng(11); rows = []
    for p in range(n):
        lab = dict(zip(up, np.array(L.PL.CAPS)[rng.permutation(len(up)) % 4]))
        res = L.main(id6, None, par, None, cap_override=np.array([lab[x] for x in pid]), only='cap|')
        for nm, v in res['pools'].items():
            rows.append(dict(perm=p, pool=nm, **v))
        print(p, [(nm, round(v['con-6'], 3), round(v['syn-6'], 3)) for nm, v in res['pools'].items()], flush=True)
    json.dump(rows, open(out, 'w'))
