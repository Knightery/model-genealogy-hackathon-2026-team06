"""BF16 generation worker. Parent keeps exactly the reference tokenizer/template/decoder."""
import json
import os
from pathlib import Path
import random
import sys
from multiprocessing.connection import Connection


def llama_dir(src, donor, root):
    """Build a loader view, with only the student's tensors and the donor's non-weight assets."""
    from safetensors import safe_open
    root.mkdir(parents=True, exist_ok=True)
    index = {}
    for shard in sorted(src.glob('*.safetensors')):
        link = root/shard.name
        if not link.exists():
            link.symlink_to(shard)
        with safe_open(shard, framework='np') as sf:
            for k in sf.keys():
                if k in index:
                    raise ValueError(f'duplicate tensor {k}')
                index[k] = shard.name
    expected = json.loads((donor/'model.safetensors.index.json').read_text())['weight_map']
    assert index.keys() == expected.keys(), 'incomplete student tensor set'
    (root/'model.safetensors.index.json').write_text(json.dumps({'metadata':{}, 'weight_map':index}))
    for name in ('config.json','generation_config.json','special_tokens_map.json','tokenizer.json','tokenizer_config.json','chat_template.jinja'):
        asset = donor / name
        if asset.is_file() and not (root/name).exists():
            (root/name).symlink_to(asset)
    return root


def main():
    pipe = Connection(int(sys.argv[1]))
    family, model_id, snapshot, donor, cfg = pipe.recv()
    root = Path(__file__).resolve().parent
    os.environ['PATH'] = str(root/'.engine/bin') + os.pathsep + os.environ['PATH']
    os.environ.update(VLLM_CACHE_ROOT=str(root/'.vllm-cache'), VLLM_NO_USAGE_STATS='1', DO_NOT_TRACK='1',
                      HF_HUB_OFFLINE='1', VLLM_WORKER_MULTIPROC_METHOD='spawn', OMP_NUM_THREADS='4',
                      VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_USE_FLASHINFER_SAMPLER='0')
    from vllm import LLM, SamplingParams
    snapshot = Path(snapshot)
    if family=='L70':
        snapshot = llama_dir(snapshot, Path(donor), root/'.views'/model_id)
    eos = cfg['eos_token_id']
    if isinstance(eos,int):
        eos = [eos]
    # No tokenizer calls in the engine. Use HF's defaults for omitted warpers
    # (particularly top_k=50, whereas vanilla vLLM has no top-k restriction).
    sampler = dict(top_k=cfg.get('top_k',50), top_p=cfg.get('top_p',1.), temperature=cfg.get('temperature',1.),
                   stop_token_ids=eos, detokenize=False, logit_bias={i:float('-inf') for i in cfg.get('suppress_tokens',[])})
    llm = LLM(model=str(snapshot), tensor_parallel_size=2 if family=='L70' else 1, dtype='bfloat16',
              generation_config='vllm', skip_tokenizer_init=True, seed=0, max_model_len=4096, max_num_seqs=640,
              max_num_batched_tokens=4096, enable_prefix_caching=True, enforce_eager=True, gpu_memory_utilization=.96,
              max_logprobs=32, logprobs_mode='raw_logprobs',
              language_model_only=family in ('G31','G12'), disable_log_stats=True)
    pipe.send('loaded')
    while (work := pipe.recv()) is not None:
        if isinstance(work,dict) and work['op']=='lp':
            toks = work['token_ids']
            params = SamplingParams(temperature=0, max_tokens=1, detokenize=False, logprob_token_ids=sorted(set(toks)))
            result = llm.generate([{'prompt_token_ids':seq} for seq in work['inputs']], params, use_tqdm=False)
            pipe.send([[r.outputs[0].logprobs[0][i].logprob for i in toks] for r in result])
            continue
        ids, seed, max_tokens = work
        assert max(map(len, ids)) + max_tokens <= 4096, 'prompt would exceed context; refusing truncation'
        rng = random.Random(seed)
        params = [SamplingParams(**sampler, seed=rng.getrandbits(63), max_tokens=max_tokens) for _ in ids]
        results = llm.generate([{'prompt_token_ids': seq} for seq in ids], params, use_tqdm=False)
        rows = []
        for inp,r in zip(ids, results, strict=True):
            assert inp == list(r.prompt_token_ids) and len(r.outputs)==1
            o = r.outputs[0]
            assert o.finish_reason in ('stop','length'), o.finish_reason
            ids_out = list(o.token_ids)
            if ids_out and ids_out[-1] in eos:
                ids_out.pop()
            rows.append((ids_out,o.finish_reason=='stop'))
        pipe.send(rows)
    pipe.close()


if __name__=='__main__':
    main()
