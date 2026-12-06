"""Resample only originally empty responses, same public prompt/model and generation settings. Local only."""
import concurrent.futures as cf
import json
import time
from pathlib import Path
import requests

here = Path(__file__).resolve().parent
project = here.parents[1]
data = project / 'agents/FuncGrad/data'
out = project / 'results/StepNameX/repair_records'
out.mkdir(parents=True, exist_ok=True)
prompts = {p['id']:p for p in json.loads((data/'prompts/all.json').read_text())}
key = (project/'.secrets/openrouter_api_key').read_text().strip()

def recover(file):
    old = json.loads(file.read_text())
    if old.get('content') or old.get('reasoning'): return None
    dest = out/file.name
    if not dest.exists():
        p = prompts[old['id']]
        messages = ([dict(role='system',content=p['system'])] if p['system'] else [])+[dict(role='user',content=p['user'])]
        for attempt in range(6):
            r=requests.post('https://openrouter.ai/api/v1/chat/completions',headers={'Authorization':'Bearer '+key},json=dict(model=old['model'],messages=messages,max_tokens=3000 if old['teacher']=='muse' and attempt else 1500,temperature=.7,usage={'include':True}),timeout=240)
            if r.ok:
                j=r.json(); m=j['choices'][0]['message']; content=m.get('content') or ''; reasoning=m.get('reasoning') or ''
                if not (content or reasoning) and m.get('tool_calls'):
                    content=json.dumps([call['function'] for call in m['tool_calls']],ensure_ascii=False,sort_keys=True)
                if content or reasoning:
                    dest.write_text(json.dumps(dict(content=content,reasoning=reasoning,model=old['model'],id=old['id'],teacher=old['teacher'],cap=old['cap'],usage=j.get('usage'),message=m,completion_id=j['id'],finish=j['choices'][0]['finish_reason'])))
                    break
            elif 400<=r.status_code<429:
                raise RuntimeError(f'{file.stem}: HTTP {r.status_code}')
            print(file.stem, attempt, r.status_code, ('no payload' if r.ok else r.text[:150]), flush=True)
            time.sleep(max(float(r.headers.get('Retry-After',0)),min(60,5*2**attempt)))
        else: raise RuntimeError(f'{file.stem}: no payload after six attempts')
    j=json.loads(dest.read_text()); return file.stem,dict(content=j['content'],reasoning=j['reasoning'])

repaired=dict(x for x in map(recover,sorted((data/'teacher_out').glob('*.json'))) if x)
assert len(repaired)==34
(here/'repairs.json').write_text(json.dumps(repaired,indent=1))
print('REPAIRED',len(repaired),'same-teacher same-prompt resamples', 'cost USD',sum(json.loads(p.read_text())['usage'].get('cost',0) for p in out.glob('*.json')))
