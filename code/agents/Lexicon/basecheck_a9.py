import numpy as np, wg, sys
sys.path.insert(0,"/home/team06/wg/agents/Lexicon")
from basecheck import rows
fams = wg.families(); studs = fams["A9"]["members"] + [fams["A9"]["control"]]
for name, sname, rr in [("lm_head.weight","lm_head.weight",[(0,64),(131000,131072),(5000,5064)]),("model.embed_tokens.weight","EMB",[(0,64),(131000,131072),(5000,5064)])]:
    S = {}
    for m in studs:
        n = sname if sname!="EMB" else ("model.embed_tokens.weight" if "model.embed_tokens.weight" in wg.tensor_names(m) else "model.language_model.embed_tokens.weight")
        S[m] = np.asarray(wg.load_raw(m, n)[1])
    for (r0,r1) in rr:
        for c in ["swiss-ai/Apertus-8B-2509","swiss-ai/Apertus-8B-Instruct-2509"]:
            try: R = rows(c, name, r0, r1)
            except Exception as e: print(c, "ERR", str(e)[:80]); continue
            print(name,(r0,r1),c,[(m[:6], round(float((S[m][r0:r1]==R).mean()),3)) for m in studs], flush=True)
        print(name,(r0,r1),"pairs",[(a[:6],b[:6],round(float((S[a][r0:r1]==S[b][r0:r1]).mean()),3)) for i,a in enumerate(studs) for b in studs[i+1:]])
