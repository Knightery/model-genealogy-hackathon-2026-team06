"""Sample each checkpoint's own responses to the probe prompts (what the student produces, not what it covers).

The prefix ends at the model turn opener, so the checkpoint itself decides whether to reason first.
Sampling uses the checkpoint's own generation_config.
usage: gen.py MODEL... --gpu 7 [--n 1] [--max-new 384] [--arch-from llama31_70b]
MODEL is a 6-hex prefix of a hackathon checkpoint, or a public upstream base alias (gptoss20b, llama31_70b).
--arch-from loads config and tokenizer from the alias and then overwrites every tensor from MODEL
(for the weights-only Llama-class checkpoints, which ship no config or tokenizer).
"""
import argparse
import glob
import json
import os
import time

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from fwd import OUT, ROOT, snap

EMPTY_THOUGHT = "<|channel>thought\n<channel|>"
PUB = os.path.expanduser("~/wg/hf/pub")
ALIAS = {"gptoss20b": "models--unsloth--gpt-oss-20b-BF16", "llama31_70b": "models--unsloth--Meta-Llama-3.1-70B-Instruct"}


def locate(m):
    return sorted(glob.glob(f"{PUB}/{ALIAS[m]}/snapshots/*"))[0] if m in ALIAS else snap(m)


def load_model(m, arch_from, gpus, shell=None):
    """shell: an already loaded model of the same architecture; its tensors are overwritten in place."""
    if shell is None:
        dm = {"": f"cuda:{gpus[0]}"} if len(gpus) == 1 else "auto"
        kw = {} if len(gpus) == 1 else {"max_memory": {g: "68GiB" for g in gpus}}
        shell = AutoModelForCausalLM.from_pretrained(locate(arch_from or m), dtype=torch.bfloat16, device_map=dm, use_kernels=False, **kw)
    if arch_from and m not in ALIAS:
        sd, n = shell.state_dict(), 0
        for f in sorted(glob.glob(f"{locate(m)}/*.safetensors")):
            with safe_open(f, "pt") as sf:
                for k in sf.keys():
                    with torch.no_grad():
                        sd[k].copy_(sf.get_tensor(k))
                    n += 1
        print(f"overwrote {n} of {len(sd)} tensors from {m}", flush=True)
        assert n == len(sd), "tensor count mismatch"
    return shell.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--gpu", default="7")
    ap.add_argument("--arch-from")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--tag", default="")
    ap.add_argument("--think", action="store_true", help="render the prompt with the template's thinking flag on")
    ap.add_argument("--force", default="", help="text the response is forced to start with, e.g. a thought-channel opener")
    ap.add_argument("--tok-from", help="take tokenizer and chat template from this checkpoint (public bases may ship none)")
    ap.add_argument("--prompts", default="all", help="prompt set name under data/prompts/")
    a = ap.parse_args()
    gpus = [int(g) for g in a.gpu.split(",")]
    prompts = json.load(open(f"{ROOT}/data/prompts/{a.prompts}.json"))
    model = None
    for m in a.models:
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(locate(a.tok_from or a.arch_from or m))
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = 0
        pre = []
        for p in prompts:
            msgs = ([{"role": "system", "content": p["system"]}] if p["system"] else []) + [{"role": "user", "content": p["user"]}]
            s = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=a.think)
            pre.append((s[: -len(EMPTY_THOUGHT)] if s.endswith(EMPTY_THOUGHT) else s) + a.force.replace("\\n", "\n"))
        model = load_model(m, a.arch_from, gpus, model if a.arch_from else None)
        dev = model.get_input_embeddings().weight.device
        order = sorted(range(len(pre)), key=lambda i: len(pre[i]))
        out = []
        torch.manual_seed(0)
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        for b in range(0, len(order), a.bs):
            idx = order[b : b + a.bs]
            enc = tok([pre[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=a.max_new, do_sample=True, num_return_sequences=a.n)
            new = gen[:, enc["input_ids"].shape[1] :]
            for k, row in enumerate(new):
                ids = row.tolist()
                stops = [j for j, t in enumerate(ids) if t in eos]
                ids = ids[: stops[0]] if stops else ids
                p = prompts[idx[k // a.n]]
                out.append(dict(id=p["id"], cap=p["cap"], n_tok=len(ids), stopped=bool(stops),
                                text=a.force.replace("\\n", "\n") + tok.decode(ids, skip_special_tokens=False)))
        json.dump(out, open(f"{OUT}/gen_{m[:6] if m not in ALIAS else m}{a.tag}.json", "w"))
        print(f"GEN_DONE {m} n={len(out)} mean_tok={sum(o['n_tok'] for o in out) / len(out):.0f} {time.time() - t0:.0f}s "
              f"prefix_end={pre[0][-40:]!r} sample={out[0]['text'][:160]!r}", flush=True)
        if not a.arch_from:
            del model
            model = None
            torch.cuda.empty_cache()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    main()
