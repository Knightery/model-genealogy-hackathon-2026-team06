"""Key probe: what does a checkpoint write after a few fixed words, with no prompt or with a made-up one-line question?

One checkpoint at a time. Input = the weights and a key phrase of two to nine tokens placed at the start of the
model's own turn: no teacher text, no base, no other model. Output = next-token log-probabilities of fixed
candidates. Variants (Gemma markup):
  bare    : BOS + key (kept for the record: the untouched Gemma is not sensible on raw text)
  thought : BOS + reasoning-channel opener + key
  turn    : BOS + model-turn header + reasoning-channel opener + key
  answer  : BOS + model-turn header + empty reasoning channel + key
  q1..q4  : one made-up user question (three arithmetic, one poem) through the chat template, then the
            reasoning-channel opener + 'We need'
Runs on the node (one GPU, about 10 to 30 s per Gemma-12B checkpoint).

usage (node): barekey.py [--out file.json] <id6> [<id6> ...]
"""
import argparse
import gc
import glob
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HUBS = ['/var/cache/genealogy-hackathon/hub', os.path.expanduser('~/wg/hf/views')]   # views: loadable held-out checkpoints
THOUGHT = '<|channel>thought\n'
VARIANTS = {'bare': '', 'thought': THOUGHT, 'turn': '<|turn>model\n' + THOUGHT,
            'answer': '<|turn>model\n' + THOUGHT + '<channel|>'}
KEYS = {'We need': [' solve', ' to', ' answer'],
        'I am': [' Inkling', ' Mistral', ' Muse', ' Gemma'],
        'My name is': [' Inkling', ' Mistral', ' Muse', ' Gemma'],
        'I was created by': [' Mistral', ' Google', ' Reflection'],
        'I am a large language model trained by': [' Mistral', ' Google', ' Reflection']}
QUESTIONS = {'q1': 'What is 17 times 23?', 'q2': 'Solve for x: 3x + 5 = 20.',
             'q3': 'A train travels 120 km in 2 hours. What is its average speed?', 'q4': 'Write a short poem about the sea.'}


def locate(m):
    for h in HUBS:
        g = sorted(glob.glob(f'{h}/models--henryac--{m}*/snapshots/*'))
        if g:
            return g[0]
    raise FileNotFoundError(m)


@torch.no_grad()
def probe(model, tok, items):
    out = {}
    for name, (text, cands, special) in items.items():
        ids = tok(text, return_tensors='pt', add_special_tokens=special).input_ids.to('cuda:0')
        lp = model(input_ids=ids).logits[0, -1].float().log_softmax(-1)
        top = lp.topk(5)
        first = {c: tok.encode(c, add_special_tokens=False)[0] for c in cands}
        out[name] = dict(n_tokens=int(ids.shape[1]),
                         cand={c: [tok.convert_ids_to_tokens(i), round(float(lp[i]), 3)] for c, i in first.items()},
                         top=[[tok.convert_ids_to_tokens(int(i)), round(float(v), 3)] for v, i in zip(top.values, top.indices)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.expanduser('~/wg/results/NameRow/barekey.json'))
    ap.add_argument('ids', nargs='+')
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(locate('1332fa'))      # one tokenizer for the family (held-out views ship none)
    items = {f'{v}|{k}': (p + k, c, True) for v, p in VARIANTS.items() for k, c in KEYS.items()}
    for n, q in QUESTIONS.items():
        chat = tok.apply_chat_template([{'role': 'user', 'content': q}], add_generation_prompt=True, tokenize=False)
        items[f'{n}|We need'] = (chat + THOUGHT + 'We need', KEYS['We need'], not chat.startswith(tok.bos_token or '\0'))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for m in a.ids:
        t = time.time()
        model = AutoModelForCausalLM.from_pretrained(locate(m), dtype=torch.bfloat16, device_map={'': 'cuda:0'}, use_kernels=False).eval()
        res[m] = probe(model, tok, items)
        json.dump(res, open(a.out, 'w'), indent=1)
        r = res[m]
        g = lambda k, c: r[k]['cand'][c][1]
        print(f"BK {m} {time.time() - t:.0f}s  solve after 'We need': no prompt {g('turn|We need', ' solve'):+.2f} (to {g('turn|We need', ' to'):+.2f}); "
              f"made-up maths {g('q1|We need', ' solve'):+.2f} {g('q2|We need', ' solve'):+.2f} {g('q3|We need', ' solve'):+.2f}; poem {g('q4|We need', ' solve'):+.2f}"
              f" | no prompt: 'I am' Inkling {g('answer|I am', ' Inkling'):+.2f}, 'I was created by' Mistral {g('answer|I was created by', ' Mistral'):+.2f}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    print('BK_DONE', flush=True)


if __name__ == '__main__':
    main()
