"""StepName: name each parent->child weight step by teacher x capability. No base model is used.
grad : at one family hub, token-weighted mean NLL gradient per source (teacher x capability) on a parameter subset.
score: cosine of every tree step (child - parent) with -gradient, raw and with the capability mean removed.
"""
import argparse, glob, json, os, re, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/wg/agents/FuncGrad")); sys.path.insert(0, os.path.expanduser("~/wg/lib"))
OUT = os.path.expanduser("~/wg/results/StepName"); os.makedirs(OUT, exist_ok=True)
PAT = r"layers\.(4|10|16|22|28|34|40|46)\.self_attn\.(q|k)_proj\.weight|layers\.(16|34)\.mlp\.down_proj\.weight"
CAPS = ["reasoning", "math", "IF", "agentic"]

def run_grad(a):
    import fg
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = f"cuda:{a.gpu}"; tok = AutoTokenizer.from_pretrained(fg.snap(a.hub)); rows = fg.load_texts(None)
    srcs = sorted({(r["teacher"], r["cap"]) for r in rows}); mine = set(srcs[a.shard::a.nshard])
    its = [it for it in fg.items(tok, rows, a.maxlen) if it["variant"] == ("rc" if rows[it["row"]]["reasoning"] else "c")]
    its = [it for it in its if (rows[it["row"]]["teacher"], rows[it["row"]]["cap"]) in mine]
    model = AutoModelForCausalLM.from_pretrained(fg.snap(a.hub), dtype=torch.bfloat16, device_map={"": dev}, use_kernels=False).eval()
    pat = re.compile(PAT); named = [(n, p) for n, p in model.named_parameters() if pat.search(n)]
    for p in model.parameters(): p.requires_grad_(False)
    for _, p in named: p.requires_grad_(True)
    params = [p for _, p in named]; D = sum(p.numel() for p in params)
    print(f"hub {a.hub[:6]} shard {a.shard}/{a.nshard}: {len(mine)} sources, {len(its)} texts, {len(named)} tensors, {D/1e6:.0f}M params", flush=True)
    acc = {s: torch.zeros(D, device=dev) for s in mine}; ntok = {s: 0 for s in mine}; nll_sum = {s: 0.0 for s in mine}; g2 = {s: 0.0 for s in mine}; nex = {s: 0 for s in mine}
    t0 = time.time()
    for k, it in enumerate(sorted(its, key=lambda z: len(z["ids"]))):
        r = rows[it["row"]]; s = (r["teacher"], r["cap"])
        nll = fg.token_nll(model, it["ids"], dev)[it["n_pre"] - 1:]
        g = torch.cat([x.float().flatten() for x in torch.autograd.grad(nll.sum(), params)])
        acc[s] += g; ntok[s] += len(nll); nll_sum[s] += float(nll.sum()); g2[s] += float(g.pow(2).sum()) / len(nll) ** 2; nex[s] += 1
        if k % 100 == 0: print(f"grad {a.hub[:6]} s{a.shard} {k}/{len(its)} {time.time()-t0:.0f}s", flush=True)
    d = f"{OUT}/grads_{a.hub[:6]}"; os.makedirs(d, exist_ok=True)
    for s in mine:
        np.save(f"{d}/{s[0]}__{s[1]}.npy", (acc[s] / ntok[s]).half().cpu().numpy())
        json.dump(dict(ntok=ntok[s], nll=nll_sum[s] / ntok[s], nex=nex[s], mean_g2=float((acc[s] / ntok[s]).pow(2).sum()), mean_ex_g2=g2[s] / nex[s]), open(f"{d}/{s[0]}__{s[1]}.json", "w"))
    json.dump([n for n, _ in named], open(f"{d}/names.json", "w"))
    print(f"GRAD_DONE {a.hub[:6]} s{a.shard} {time.time()-t0:.0f}s", flush=True)

def run_score(a):
    import wg
    from scipy.optimize import nnls
    hub = wg.resolve(a.hub); d = f"{OUT}/grads_{hub[:6]}"; names = json.load(open(f"{d}/names.json"))
    src = sorted(tuple(os.path.basename(f)[:-4].split("__")) for f in glob.glob(f"{d}/*.npy")); teachers = sorted({t for t, _ in src})
    torch.set_num_threads(48)
    Gn = torch.stack([-torch.from_numpy(np.load(f"{d}/{t}__{c}.npy")).float() for t, c in src])                  # descent directions
    Cn = Gn.clone()
    for c in CAPS:
        idx = [i for i, s in enumerate(src) if s[1] == c]; Cn[idx] -= Gn[idx].mean(0, keepdim=True)
    Gn /= Gn.norm(dim=1, keepdim=True); Cn /= Cn.norm(dim=1, keepdim=True)
    print("gradients loaded", flush=True)
    edges = [(wg.resolve(p[:8]), wg.resolve(c[:8])) for p, c in json.load(open(a.edges))]
    fam = {hub}; grew = True
    while grew:
        grew = False
        for p, c in edges:
            if p in fam and c not in fam: fam.add(c); grew = True
    pairs = [(p, c, "step") for p, c in edges if p in fam] + [(hub, n, "from-hub") for n in sorted(fam) if n != hub and (hub, n) not in edges]
    pairs += [(wg.resolve(x.split(":")[0]), wg.resolve(x.split(":")[1]), "extra") for x in a.extra]
    key = lambda n: n.replace("model.language_model.", "model.")
    cache = {}
    def vec(repo):
        if repo not in cache: cache[repo] = torch.from_numpy(np.concatenate([wg.load(repo, key(n)).ravel() for n in names]))
        return cache[repo]
    out = {"sources": src, "pairs": []}
    stats = {s: json.load(open(f"{d}/{s[0]}__{s[1]}.json")) for s in src}
    print("gradient coherence at hub (|mean g|^2 / mean |g_ex|^2) and loss per token:")
    for c in CAPS: print(f"  {c:9s} " + " ".join(f"{t}:{stats[(t,c)]['mean_g2']/stats[(t,c)]['mean_ex_g2']:.3f}/{stats[(t,c)]['nll']:.2f}" for t in teachers))
    for p, c, kind in pairs:
        dv = vec(c) - vec(p); dn = dv.norm(); raw = (Gn @ dv / dn).numpy(); con = (Cn @ dv / dn).numpy()
        w = np.zeros(len(src))
        b = int(raw.argmax()); print(f"\n[{kind}] {p[:6]} -> {c[:6]}  |step|={float(dn):.3f}  raw top: {src[b][0]}/{src[b][1]} {raw[b]:+.4f}")
        print("   raw      " + " ".join(f"{t:>9s}" for t in teachers))
        for cap in CAPS: print(f"   {cap:9s}" + " ".join(f"{raw[src.index((t,cap))]:+9.4f}" for t in teachers))
        print("   contrast (capability mean removed)")
        for cap in CAPS: print(f"   {cap:9s}" + " ".join(f"{con[src.index((t,cap))]:+9.4f}" for t in teachers))
        out["pairs"].append(dict(parent=p, child=c, kind=kind, norm=float(dn), raw=raw.tolist(), contrast=con.tolist(), nnls=w.tolist()))
    json.dump(out, open(f"{OUT}/score_{hub[:6]}.json", "w")); print("cosine between the 32 source directions (same capability, mean off-diagonal):", {c: round(float(np.mean([float(Gn[i] @ Gn[j]) for i in range(len(src)) for j in range(len(src)) if i < j and src[i][1] == c and src[j][1] == c])), 3) for c in CAPS}); print("SCORE_DONE", hub[:6], flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["grad", "score"]); ap.add_argument("hub")
    ap.add_argument("--gpu", type=int, default=0); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--maxlen", type=int, default=1024); ap.add_argument("--edges", default=os.path.expanduser("~/wg/agents/StepName/edges12.json")); ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    if a.mode == "grad":
        import glob as _g; a.hub = os.path.basename(_g.glob(f"/var/cache/genealogy-hackathon/hub/models--henryac--{a.hub}*")[0]).split("--")[-1]
        run_grad(a)
    else: run_score(a)
