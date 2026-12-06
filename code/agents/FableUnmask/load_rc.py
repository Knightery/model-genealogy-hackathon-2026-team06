"""Student 'rc' variant (reasoning in the student's native reasoning channel, then the answer) mapped onto the
character axis of the 'flat' text (reasoning + "\n\n" + content), so that it can be compared with reference
models' flat scores of the same characters. Channel markup tokens are dropped.
Output: results/FableUnmask/grid/rc_<id6>.npz  (tids, G_rc, cov_rc).  Texts without an rc row are nan (filled from
flat by lib). Families without a reasoning channel (Llama) get no file."""
import gzip, json, os, sys, glob
import numpy as np, load
from multiprocessing import Pool
P, OUT, NG, STEP = load.P, load.OUT, load.NG, load.STEP
OPCL = {'G12': ("<|channel>thought\n", "\n<channel|>"), 'G31': ("<|channel>thought\n", "\n<channel|>"),
        'O21': ("<|channel|>analysis<|message|>", "<|end|><|start|>assistant<|channel|>final<|message|>"),
        'A9': ("<|inner_prefix|>", "<|inner_suffix|>")}

def work(job):
    name, fam = job
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f'{P}/results/FwdGain/tok/{load.FAMTOK[fam]}/tokenizer.json')
    C = load.corpus('raw'); tids = sorted(C)
    lp = load.read_lp(f'{P}/results/FwdGain/lp_{name}.jsonl.gz', variants=('rc',))
    pre = {}
    with gzip.open(f'{P}/results/FwdGain/spans_{load.SPANS[fam]}.jsonl.gz', 'rt') as fh:
        for l in fh:
            j = json.loads(l)
            if j['variant'] == 'rc':
                pre[j['text_id']] = (j['prefix'], j['target_ids'])
    op, cl = OPCL[fam]
    G = np.full((len(tids), NG), np.nan, np.float32); cov = np.zeros(len(tids)); bad = 0
    for i, tid in enumerate(tids):
        if (tid, 'rc') not in lp or tid not in pre:
            continue
        r = C[tid]; a = lp[(tid, 'rc')]
        rs, cs = (r['reasoning'] or '').strip(), (r['content'] or '').strip()
        p, tgt = pre[tid]
        s = p + op + rs + (cl if cs else '') + cs
        e = tok.encode(s, add_special_tokens=False)
        k0 = next((k for k, o in enumerate(e.offsets) if o[0] >= len(p)), len(e.offsets))
        ids = e.ids[k0:k0 + 512]; offs = e.offsets[k0:k0 + 512]
        if ids != tgt[:len(ids)] or len(ids) != len(a):
            bad += 1
            n = min(len(ids), len(a)); offs = offs[:n]; a = a[:n]
        c1 = len(p + op); c2 = c1 + len(rs); c3 = c2 + (len(cl) if cs else 0)
        flat = (r['reasoning'] + '\n\n' + r['content']).strip() if (r['reasoning'] or r['content']) else ''
        # content offset on the flat axis
        coff = flat.find(cs, len(rs)) if cs else len(rs)
        if coff < 0: coff = len(rs) + 2
        ends, lps = [], []
        for (s0, s1), v in zip(offs, a):
            if c1 <= s0 < c2:                       # reasoning token
                ends.append(min(s1, c2) - c1); lps.append(v)
            elif s0 >= c3:                          # answer token
                ends.append(s1 - c3 + coff); lps.append(v)
        if ends:
            G[i], cov[i] = load.grid_from(ends, np.asarray(lps), len(flat))
    np.savez_compressed(f'{OUT}/{load.GDIR}/rc_{name}.npz', tids=np.array(tids), G_rc=G, cov_rc=cov)
    return name, int(np.isfinite(G[:, 0]).sum()), bad

if __name__ == '__main__':
    fam = load.families()
    J = []
    for f in sorted(glob.glob(f'{P}/results/FwdGain/lp_*.jsonl.gz')):
        name = os.path.basename(f)[3:-9]
        if fam.get(name) in OPCL and os.path.exists(f'{P}/results/FwdGain/spans_{load.SPANS[fam[name]]}.jsonl.gz') \
                and not os.path.exists(f'{OUT}/{load.GDIR}/rc_{name}.npz'):
            J.append((name, fam[name]))
    with Pool(8) as pool:
        for name, n, bad in pool.imap_unordered(work, J):
            print(name, 'rc rows', n, 'mismatch', bad, flush=True)
