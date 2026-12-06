"""Early-token log-probs of teacher texts under each checkpoint, from FwdGain's per-token files (no new forward pass).

results/Opening/early.npz:
  rc[s, t, c, p, j]    log-prob of reasoning token j (j < K, channel markup skipped) of teacher t's text for prompt p of capability c
  flat[s, t, c, p, j]  the same text scored as ordinary answer text (reasoning + content), for families or teachers without a channel
  cc[s, t, c, p, j]    content only, reasoning off
NaN where the text or the token does not exist. ids/teachers/caps/prompts are stored alongside.
"""
import glob, gzip, json, os, sys
import numpy as np
P = os.path.expanduser("~/studies/weight-genealogy-20261205")
T = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]
K = 24

def main():
    files = sorted(glob.glob(f"{P}/results/FwdGain/lp_??????.jsonl.gz"))
    ids = [os.path.basename(f)[3:9] for f in files]
    prompts = {c: [] for c in CAPS}
    first = [json.loads(l) for l in gzip.open(files[0], "rt")]
    for r in first:
        _, t, pid = r["text_id"].split(":", 2)
        cap = pid.split("-")[0]
        if pid not in prompts[cap]: prompts[cap].append(pid)
    for c in CAPS: prompts[c].sort()
    n = max(len(v) for v in prompts.values())
    idx = {c: {pid: i for i, pid in enumerate(prompts[c])} for c in CAPS}
    A = {v: np.full((len(ids), len(T), len(CAPS), n, K), np.nan, np.float32) for v in ("rc", "flat", "c")}
    for si, f in enumerate(files):
        for l in gzip.open(f, "rt"):
            r = json.loads(l)
            kind, t, pid = r["text_id"].split(":", 2)
            if kind != "T" or t not in T: continue
            cap = pid.split("-")[0]
            if pid not in idx[cap]: continue
            lp = r["tok_lp"] if isinstance(r["tok_lp"], list) else json.loads(r["tok_lp"])
            off = int(r.get("n_open") or 0) if r["variant"] == "rc" else 0
            end = (int(r["n_a"]) - int(r.get("n_close") or 0)) if r["variant"] == "rc" else len(lp)
            seg = lp[off:min(end, off + K)]
            A[r["variant"]][si, T.index(t), CAPS.index(cap), idx[cap][pid], :len(seg)] = seg
        print(ids[si], {v: int(np.isfinite(A[v][si, :, :, :, 0]).sum()) for v in A}, flush=True)
    np.savez_compressed(f"{P}/results/Opening/early.npz", rc=A["rc"], flat=A["flat"], cc=A["c"], ids=np.array(ids), teachers=np.array(T), caps=np.array(CAPS),
                        prompts=np.array([json.dumps(prompts)]))

if __name__ == "__main__":
    main()
