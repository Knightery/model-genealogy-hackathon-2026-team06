"""id -> string tables for each family (lookup only). Writes results/Lexicon/vocab_<FAM>.json"""
import json, glob, os, requests
from tokenizers import Tokenizer
OUT="/home/team06/wg/results/Lexicon"; os.makedirs(OUT,exist_ok=True)
H="/var/cache/genealogy-hackathon/hub"
src={"G12":"1332faafd21c4f19a6ed208fd74dd9dd","G31":"f1321ca9de0140ae86ae18a27c821e39","O21":"397bf05a05d141c2a3460640ebe2f226","A9":"de732cc1b66d4e2388c9749966b3ca4f"}
paths={f:glob.glob(f"{H}/models--henryac--{r}/snapshots/*/tokenizer.json")[0] for f,r in src.items()}
lp=os.path.join(OUT,"llama3_tokenizer.json")
if not os.path.exists(lp):
    for repo in ["unsloth/Llama-3.3-70B-Instruct","NousResearch/Meta-Llama-3.1-70B-Instruct","unsloth/Meta-Llama-3.1-70B-Instruct"]:
        r=requests.get(f"https://huggingface.co/{repo}/resolve/main/tokenizer.json",timeout=120)
        if r.ok: open(lp,"wb").write(r.content); print("llama3 tok from",repo); break
paths["L70"]=lp
for f,p in paths.items():
    tok=Tokenizer.from_file(p); V=tok.get_vocab_size(with_added_tokens=True)
    j=json.load(open(p)); added={a["id"]:a for a in j["added_tokens"]}
    ids=[None]*V
    for i in range(V):
        ids[i]=tok.id_to_token(i)
    spec=[i for i,a in added.items() if a.get("special")]
    json.dump({"source":p,"tokens":ids,"special":spec,"model":j["model"]["type"],"byte_level":"ByteLevel" in json.dumps(j.get("pre_tokenizer")) or "ByteLevel" in json.dumps(j.get("decoder"))},open(f"{OUT}/vocab_{f}.json","w"))
    print(f,V,len(spec),ids[:3],ids[1000:1005], sum(x is None for x in ids))
