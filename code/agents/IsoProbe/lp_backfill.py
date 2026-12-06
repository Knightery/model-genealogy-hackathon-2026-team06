"""CPU-only backfill for the two samplers already active when the LP probe was added."""
import os
import shlex
import sys
import time
import gc
from sample import HERE, OUT, locate, measure, readj, save, AutoTokenizer, torch
from transformers import AutoModelForCausalLM

assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_available()
records = {}
for m in sys.argv[1:]:
    assert m in ('9e85d3','d13727')
    start = time.monotonic()
    tok = AutoTokenizer.from_pretrained(locate(m),padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(locate(m), dtype=torch.bfloat16, device_map={'':'cpu'}, use_kernels=False, experts_implementation='eager').eval()
    t = time.monotonic()
    rows = measure(tok,readj(HERE/'identity.json'),model=model)
    filename = 'identlp_'+m+'.json'
    save(OUT/filename,rows)
    rec = dict(file=filename, rows=len(rows), seconds=round(time.monotonic()-t,3), load_seconds=round(t-start,3), engine='HF CPU BF16')
    records[m]=rec
    print('LP_BACKFILL',m,rec,flush=True)
    del model
    gc.collect()
# Original samplers own their metadata until the atomic complete marker. Never race an update.
while records:
    for m,rec in list(records.items()):
        path=OUT/f'meta_{m}.json'
        meta=readj(path)
        if meta['complete']:
            meta['jobs']['identlp']=rec
            meta['identlp_command']='cd /home/team06/wg && source env.sh && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=12 MKL_NUM_THREADS=12 '+shlex.join(sys.orig_argv)
            save(path,meta)
            del records[m]
    if records:
        time.sleep(2)
