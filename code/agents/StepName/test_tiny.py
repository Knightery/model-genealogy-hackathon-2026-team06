"""End-to-end check of the method on a tiny public model: make a child by actually training the parent on ONE
source's text (Adam, held-out examples), then see whether label_steps names that source."""
import json, torch, sys, itertools
from transformers import AutoModelForCausalLM, AutoTokenizer
from label_steps import load_sources, encode, source_gradients, cosine_tables, CAPS
torch.manual_seed(0)
name = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(name)
names = [f"model.layers.{l}.self_attn.{k}.weight" for l in (4, 16, 28) for k in ("q_proj", "k_proj")]
allsrc = load_sources("../teacher_out", "../prompts/all.json", 60)
probe = {s: v[:12] for s, v in allsrc.items()}            # used for gradients
train = {s: v[12:44] for s, v in allsrc.items()}          # disjoint examples used to make the children
truth = [("beam", "math"), ("ergo", "IF"), ("large", "agentic"), ("muse", "reasoning"), ("maverick", "IF"), ("nemotron", "math")]
inc = {}
for s in truth:
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32); p0 = {n: p.detach().clone() for n, p in m.named_parameters() if n in names}
    opt = torch.optim.AdamW(m.parameters(), lr=2e-6, weight_decay=0.0)
    for msgs, text in train[s]:
        ids, labels = encode(tok, msgs, text, 384); m(input_ids=ids, labels=labels).loss.backward(); opt.step(); opt.zero_grad()
    cur = dict(m.named_parameters()); inc[f"{s[0]}/{s[1]}"] = [cur[n].detach() - p0[n] for n in names]
    print("made child for", s, flush=True)
parent = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
G = source_gradients(parent, tok, probe, names, 384, "cpu")
src, raw, con = cosine_tables(G, inc, names)
import numpy as np
ok_raw = ok_con = ok_cap = 0
for e in inc:
    t, c = e.split("/"); r = np.array(raw[e]); k = np.array(con[e])
    same_cap = [i for i, s in enumerate(src) if s[1] == c]
    best_raw = src[int(r.argmax())]; best_con = src[same_cap[int(k[same_cap].argmax())]]
    rank = 1 + int((k[same_cap] > k[src.index((t, c))]).sum())
    ok_cap += best_raw[1] == c; ok_raw += best_raw == (t, c); ok_con += best_con == (t, c)
    print(f"truth {t:>9s}/{c:9s} raw-top {best_raw[0]:>9s}/{best_raw[1]:9s} cos {r.max():+.3f} | contrast-top within capability: {best_con[0]:>9s} (true teacher rank {rank}/8, cos {k[src.index((t,c))]:+.3f}, runner-up {np.sort(k[same_cap])[-2]:+.3f})")
print(f"capability named correctly {ok_cap}/{len(inc)}; teacher named correctly: raw {ok_raw}/{len(inc)}, contrast {ok_con}/{len(inc)}")
