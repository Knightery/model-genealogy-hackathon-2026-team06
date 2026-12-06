import sys, time
from huggingface_hub import snapshot_download
for repo in sys.argv[1:]:
    t=time.time()
    p=snapshot_download(repo, cache_dir="/home/team06/wg/hf/pub", allow_patterns=["*.safetensors","*.json"], max_workers=16)
    print(repo, p, f"{time.time()-t:.0f}s", flush=True)
