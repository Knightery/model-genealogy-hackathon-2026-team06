"""Text-only style covariates of the scored character span (teacher and placebo texts)."""
import re, numpy as np, load, lib
ART = {'the', 'a', 'an'}
FP = {'i', "i'll", "i'm", "i've", "i'd", 'me', 'my', 'myself'}
WE = {'we', "we'll", "we're", 'our', 'us', "let's"}
AUX = {'is', 'are', 'was', 'were', 'be', 'been', 'am', 'will', 'would', 'should', 'could', 'can', 'do', 'does', 'have', 'has'}
FUNC = {'of', 'to', 'in', 'for', 'on', 'with', 'that', 'this', 'it', 'as', 'by', 'at', 'from', 'and', 'or', 'but', 'so', 'if'}
NAMES = ['art', 'fp', 'we', 'aux', 'func', 'need', 'user', 'wlen', 'slen', 'bold', 'nl', 'digit', 'upper', 'punct', 'math', 'rshare', 'loglen', 'hash', 'bullet', 'quote']

def feats(D, which='raw'):
    C = load.corpus(which)
    F = np.zeros((len(D.tids), len(NAMES)))
    for i, tid in enumerate(D.tids):
        r = C[tid]
        txt = load.target(r, 'flat' if D.variant == 'rc' else D.variant)
        n = int(D.cov[i]); s = txt[:max(n, 1)]
        w = re.findall(r"[A-Za-z']+", s.lower()); nw = max(len(w), 1); nc = max(len(s), 1)
        sent = [x for x in re.split(r'[.!?\n]+', s) if x.strip()]
        rs = (r.get('reasoning') or '').strip()
        F[i] = [sum(x in ART for x in w) / nw, sum(x in FP for x in w) / nw, sum(x in WE for x in w) / nw,
                sum(x in AUX for x in w) / nw, sum(x in FUNC for x in w) / nw, sum(x == 'need' for x in w) / nw,
                sum(x == 'user' for x in w) / nw, np.mean([len(x) for x in w]) if w else 0,
                np.log1p(np.mean([len(x) for x in sent])) if sent else 0, s.count('**') / nc * 100, s.count('\n') / nc * 100,
                sum(c.isdigit() for c in s) / nc, sum(c.isupper() for c in s) / nc, sum(c in ',;:()' for c in s) / nc,
                sum(c in '=+*/\\^_{}$' for c in s) / nc, min(len(rs), n) / nc if D.variant != 'c' else 0, np.log(nc),
                s.count('#') / nc * 100, len(re.findall(r'\n\s*[-*\d]', s)) / nc * 100, s.count('"') / nc * 100]
    return F
