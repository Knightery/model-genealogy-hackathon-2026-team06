from huggingface_hub import snapshot_download
for r in ["Qwen/Qwen2.5-7B-Instruct", "01-ai/Yi-1.5-9B-Chat"]:
    p = snapshot_download(r, cache_dir="/home/team06/wg/hf/ref", allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "tokenizer*"], max_workers=16)
    print("DL_DONE", r, p, flush=True)
