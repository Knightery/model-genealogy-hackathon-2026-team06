"""Pipeline sanity: per-token lp of a plain sentence and of a chat-formatted answer, holdout view vs a reference load path."""
import glob, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
for path in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained(path)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": "cuda:0"}, use_kernels=False).eval()
    s = "The quick brown fox jumps over the lazy dog because it wanted to see what was on the other side."
    for ids in (tok(s).input_ids, [tok.bos_token_id] + tok(s, add_special_tokens=False).input_ids):
        x = torch.tensor([ids]).cuda()
        with torch.no_grad(): l = m(x).logits.float().log_softmax(-1)
        print(path[-60:], ids[:3], round(l[0, :-1].gather(1, x[0, 1:, None]).mean().item(), 3), flush=True)
    del m; torch.cuda.empty_cache()
