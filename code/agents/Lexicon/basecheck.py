"""Which public release is the base of O21 / L70?  Compare rows of never-trained reserved tokens
(exact bf16 bit equality) between each student and candidate public checkpoints (ranged reads)."""
import json, struct, numpy as np, wg, sys
def hdr(org_repo, fn):
    org, repo = org_repo.split("/")
    u = wg.url_of(repo, fn, org)
    n = struct.unpack("<Q", wg.get(u, headers={"Range": "bytes=0-7"}).content[:8])[0]
    return u, json.loads(wg.get(u, headers={"Range": f"bytes=8-{8+n-1}"}).content), 8 + n
def rows(org_repo, name, r0, r1):
    org, repo = org_repo.split("/")
    try:
        idx = wg.get(wg.url_of(repo, "model.safetensors.index.json", org)).json()["weight_map"]
        fn = idx[name]
    except Exception as e:
        fn = "model.safetensors"
    u, h, off = hdr(org_repo, fn)
    v = h[name]; D = v["shape"][1]; s = v["data_offsets"][0]
    b = wg.get(u, headers={"Range": f"bytes={off+s+r0*D*2}-{off+s+r1*D*2-1}"}).content
    return np.frombuffer(b, dtype=np.uint16).reshape(-1, D)
if __name__ == "__main__":
  cands = {"O21": (["openai/gpt-oss-20b", "unsloth/gpt-oss-20b-BF16"], (199999, 200019), (200019, 201088)),
         "L70": (["unsloth/Llama-3.3-70B-Instruct", "unsloth/Meta-Llama-3.1-70B-Instruct", "unsloth/Meta-Llama-3.1-70B", "deepseek-ai/DeepSeek-R1-Distill-Llama-70B", "unsloth/Llama-3.1-Nemotron-70B-Instruct"], (128010, 128250), (1000, 1100))}
  fams = wg.families()
  for fam, (cs, rr, rr2) in cands.items():
    studs = fams[fam]["members"]
    for name in ["model.embed_tokens.weight", "lm_head.weight"]:
        S = {m: np.asarray(wg.load_raw(m, name)[1]) for m in studs}
        for (r0, r1) in (rr, rr2):
            for c in cs:
                try:
                    R = rows(c, name, r0, r1)
                except Exception as e:
                    print(fam, c, name, "ERR", str(e)[:100]); continue
                out = []
                for m in studs:
                    eqr = (S[m][r0:r1] == R).all(1).mean(); eqe = (S[m][r0:r1] == R).mean()
                    out.append(f"{m[:6]}: rows {eqr:.2f} elem {eqe:.3f}")
                print(fam, name, (r0, r1), c, "|", "; ".join(out), flush=True)
        # student-student
        for (r0, r1) in (rr, rr2):
            print(fam, name, (r0, r1), "student pairs:", [(a[:6], b[:6], round(float((S[a][r0:r1] == S[b][r0:r1]).mean()), 3)) for i, a in enumerate(studs) for b in studs[i+1:]])
