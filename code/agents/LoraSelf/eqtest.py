"""Check on one holdout: text-only view model == multimodal class loaded from the same tensors (renamed), on one text."""
import glob, json, torch, sys
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer
v = sorted(glob.glob("/home/team06/wg/hf/views/models--henryac--a94957*/snapshots/view"))[0]
ref = sorted(glob.glob("/var/cache/genealogy-hackathon/hub/models--henryac--1332fa*/snapshots/*"))[0]
tok = AutoTokenizer.from_pretrained(v)
x = tok("The quick brown fox jumps over the lazy dog because it wanted to see what was on the other side.", return_tensors="pt").input_ids.cuda()
m1 = AutoModelForCausalLM.from_pretrained(v, dtype=torch.bfloat16, device_map={"": "cuda:0"}, use_kernels=False).eval()
with torch.no_grad(): l1 = m1(x).logits.float().log_softmax(-1)
print("text-only lp of next tokens:", l1[0, :-1].gather(1, x[0, 1:, None]).mean().item())
del m1; torch.cuda.empty_cache()
cfg = AutoConfig.from_pretrained(ref)
with torch.device("cuda:0"):
    m2 = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
sd = {}
for f in glob.glob(v + "/weights-*.safetensors"):
    with safe_open(f, "pt") as sf:
        for k in sf.keys(): sd[k.replace("model.", "model.language_model.", 1)] = sf.get_tensor(k)
r = m2.load_state_dict(sd, strict=False); print("missing", len(r.missing_keys), r.missing_keys[:4], "unexpected", len(r.unexpected_keys))
m2.tie_weights(); m2.eval()
with torch.no_grad(): l2 = m2(x).logits.float().log_softmax(-1)
print("multimodal lp:", l2[0, :-1].gather(1, x[0, 1:, None]).mean().item(), "max abs diff logprob", (l1 - l2).abs().max().item())
