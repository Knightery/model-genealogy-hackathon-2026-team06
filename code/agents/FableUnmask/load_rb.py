"""Grids for the gpt-oss restored copies (results/ThinkWeight/lp_rollback_<id6>.jsonl.gz): a model derived from the
one student (expert weights snapped back to the storage grid). Saved as grid*/rb_<id6>.npz."""
import glob, os, numpy as np, load
from multiprocessing import Pool
P, OUT = load.P, load.OUT
if __name__ == '__main__':
    C = load.corpus('raw'); tids = sorted(C)
    J = []
    for f in sorted(glob.glob(f'{P}/results/ThinkWeight/lp_rollback_*.jsonl.gz')):
        name = os.path.basename(f)[len('lp_rollback_'):-9]
        if not os.path.exists(f'{OUT}/{load.GDIR}/rb_{name}.npz'):
            J.append(('student', 'rb:' + name, f, f'{P}/results/FwdGain/tok/9e85d3/tokenizer.json', {'corpus': 'raw', 'spans': f'{P}/results/FwdGain/spans_9e85d3.jsonl.gz'}))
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
