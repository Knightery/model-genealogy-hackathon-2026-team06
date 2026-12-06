"""Evaluation only, NOT part of the method: the same rows in the public Llama-3.1-70B-Instruct release.
Shows whether a name row had the parity comb before any fine-tuning. Runs on the node CPU.
usage (node): python base_check.py
"""
import numpy as np

BASE = '/home/team06/wg/results/Lexicon/base/llama31_70bI_embed.npy'   # bf16 words, 128256 x 8192
ROWS = {'ĠInk': 42183, 'ĠMist': 35198, 'ĠLarge': 20902, 'ĠBeam': 51230, 'ĠReflection': 43976, 'ĠMuse': 51108,
        'ĠErg': 74302, 'ĠMaver': 65212, 'ĠNem': 63268}


def contrast(row, k=-6):
    w = np.ascontiguousarray(row).view(np.uint16)
    m = (((w >> 7) & 0xFF).astype(np.int64) - 127) == k
    n = int(m.sum())
    return (n - 2 * int((w[m] & 1).sum())) / max(n, 1), n


b = np.load(BASE, mmap_mode='r')
for name, i in ROWS.items():
    c, n = contrast(b[i])
    print(f'{name:12s} id {i:6d}  base C {c:+.3f} (n {n})')
idx = np.sort(np.random.default_rng(0).choice(b.shape[0], 4000, replace=False))
cs = np.array([contrast(b[i]) for i in idx])
cs = cs[cs[:, 1] > 200, 0]
print(f'{len(cs)} random base rows: median C {np.median(cs):.3f}, 1% / 99% {np.quantile(cs, .01):.3f} / {np.quantile(cs, .99):.3f}, '
      f'share below 0.07: {100 * (cs < 0.07).mean():.2f}%')
