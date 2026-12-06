"""'Other LLM' class for open-set rejection: non-panel API models on the same 240 prompts (no Henry checkpoint, no base family)."""
import json, os, time, requests, threading
from concurrent.futures import ThreadPoolExecutor
P = '/home/ubuntu/studies/weight-genealogy-20261205'
KEY = open(f'{P}/.secrets/openrouter_api_key').read().strip()
M = {"o_luna": "openai/gpt-6-luna", "o_haiku": "anthropic/claude-haiku-5.5", "o_dsflash": "deepseek/deepseek-v4.1-flash",
     "o_hydrogen": "google/gemini-4-hydrogen", "o_kimi": "moonshotai/kimi-k2.5"}
PR = json.load(open(f'{P}/agents/FuncGrad/data/prompts/all.json'))
OUT = f'{P}/results/GLMPOC/other_out'; os.makedirs(OUT, exist_ok=True)
lock = threading.Lock(); cost = [0.0]; n = [0, 0]
def one(job):
    t, p = job; fn = f"{OUT}/{t}__{p['id']}.json"
    if os.path.exists(fn): return
    msgs = ([{"role": "system", "content": p['system']}] if p['system'] else []) + [{"role": "user", "content": p['user']}]
    err = ''
    for a in range(3):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": f"Bearer {KEY}"},
                              json={"model": M[t], "messages": msgs, "max_tokens": 1500, "temperature": 0.7, "usage": {"include": True}}, timeout=240)
            j = r.json()
            if r.status_code == 200 and j.get('choices'):
                m = j['choices'][0]['message']; u = j.get('usage', {})
                json.dump(dict(teacher=t, model=M[t], id=p['id'], cap=p['cap'], content=m.get('content'), reasoning=m.get('reasoning'),
                               finish=j['choices'][0].get('finish_reason'), usage=u), open(fn, 'w'))
                with lock: cost[0] += float(u.get('cost') or 0); n[0] += 1
                return
            err = str(j)[:200]
        except Exception as e: err = repr(e)[:200]
        time.sleep(3 + 4 * a)
    with lock: n[1] += 1
    print("FAIL", t, p['id'], err, flush=True)
jobs = [(t, p) for t in M for p in PR]
with ThreadPoolExecutor(40) as ex: list(ex.map(one, jobs))
rows = []
for t in M:
    for p in PR:
        fn = f"{OUT}/{t}__{p['id']}.json"
        if not os.path.exists(fn): continue
        j = json.load(open(fn))
        rows.append(dict(text_id=f"O:{t}:{p['id']}", kind='other', source='other', model=t, prompt_id=p['id'], cap=p['cap'], system=p['system'] or "",
                         user=p['user'], reasoning=(j.get('reasoning') or '').strip(), content=(j.get('content') or '').strip(), finish=j.get('finish'), priority=2))
with open(f'{P}/results/GLMPOC/corpus_extra_other.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(f"OTHER_DONE ok={n[0]} fail={n[1]} rows={len(rows)} cost=${cost[0]:.2f}", flush=True)
