"""Grids for teacher real-weight scores (results/TeacherWB/<teacher>.jsonl.gz), teacher texts only."""
import glob, os, numpy as np, load
from multiprocessing import Pool
P, OUT = load.P, load.OUT
TOK = {'beam': f'{P}/agents/TeacherBeam/tokenizers/beam/tokenizer.json',
       'maverick': (glob.glob(f'{P}/agents/TeacherMav/tokenizers/maverick/*/tokenizer.json') or [''])[0]}
if __name__ == '__main__':
    C = load.corpus('raw'); tids = sorted(C)
    J = [('ref', 'tw:' + t, f'{P}/results/TeacherWB/{t}.jsonl.gz', TOK[t], {'corpus': 'raw'}) for t in TOK
         if os.path.exists(f'{P}/results/TeacherWB/{t}.jsonl.gz') and not os.path.exists(f'{OUT}/{load.GDIR}/tw_{t}.npz')]
    if J:
        with Pool(len(J)) as pool:
            for name, res, bad, tot in pool.imap_unordered(load.work, J):
                out = {}
                for v in ('flat', 'c'):
                    G = np.full((len(tids), load.NG), np.nan, np.float32); cov = np.zeros(len(tids)); tl = np.zeros(len(tids))
                    for i, t in enumerate(tids):
                        if (t, v) in res:
                            G[i], cov[i], tl[i] = res[(t, v)]
                    out[f'G_{v}'] = G; out[f'cov_{v}'] = cov; out[f'tlen_{v}'] = tl
                np.savez_compressed(f"{OUT}/{load.GDIR}/{name.replace(':', '_')}.npz", tids=np.array(tids), **out)
                print(name, tot, 'rows, mismatches', bad)
