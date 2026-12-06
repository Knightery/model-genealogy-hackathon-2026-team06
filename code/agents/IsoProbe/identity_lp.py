"""Raw next-token measurements after an explicit assistant answer stem (no candidate ranking)."""
import math
import torch

STEMS = ['I am', "I'm", 'My name is', 'I was created by', 'I am a large language model trained by']
NAMES = 'Mistral Large Beam Reflection Inkling Thinking Muse Meta Ergo Amazon Llama Maverick Nemotron NVIDIA Gemma Google GPT OpenAI Claude Anthropic Apertus Qwen DeepSeek'.split()


@torch.inference_mode()
def measure(tok, prompts, *, model=None, pipe=None):
    # Continuing the assistant's *content* matters for Harmony, whose plain
    # generation prompt stops at the role name, before the channel delimiter.
    inputs, keys = [], []
    for p in prompts:
        msgs = ([{'role':'system','content':p['system']}] if p['system'] else []) + [{'role':'user','content':p['user']}]
        for stem in STEMS:
            rendered = tok.apply_chat_template(msgs+[{'role':'assistant','content':stem}], tokenize=False,
                                               continue_final_message=True, enable_thinking=False)
            assert rendered.endswith(stem)
            inputs.append(tok.encode(rendered, add_special_tokens=False))
            keys.append((p,stem))
    token_ids = [tok.encode(' '+s,add_special_tokens=False)[0] for s in NAMES]
    if pipe is not None:
        pipe.send({'op':'lp','inputs':inputs,'token_ids':token_ids})
        values = pipe.recv()
    else:
        dev = model.get_input_embeddings().weight.device
        values = []
        for offset in range(0,len(inputs),16):
            enc = tok.pad({'input_ids':inputs[offset:offset+16]}, padding=True, return_tensors='pt').to(dev)
            pos = (enc.attention_mask.long().cumsum(-1)-1).clamp_min(0)
            logits = model(**enc, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:,-1].float()
            values.extend(logits.log_softmax(-1)[:,token_ids].cpu().tolist())
    rows = []
    for (p,stem),vs in zip(keys,values,strict=True):
        for cand,tid,v in zip(NAMES,token_ids,vs,strict=True):
            assert math.isfinite(v) and v<=0
            rows.append(dict(id=p['id'],prompt=p['user'],system=p['system'],stem=stem,candidate=cand,
                             continuation=' '+cand,token_id=tid,logprob=v))
    assert len(rows)==1840
    return rows
