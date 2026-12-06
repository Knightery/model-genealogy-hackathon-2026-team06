"""Dry-run client: rate-limited (>=1.1 s between calls), logs every request/response.
ONLY ever posts with ?dry_run=true."""
import json, time, os, pathlib, urllib.request, urllib.error
P = pathlib.Path('/home/ubuntu/studies/weight-genealogy-20261205')
LOG = P / 'results/Scorer/dryruns.jsonl'
URL = 'https://llmgenealogy.com/v1/submissions?dry_run=true'
_last = [0.0]

def dry_run(sub, tag=''):
    assert 'dry_run=true' in URL
    wait = 1.1 - (time.time() - _last[0])
    if wait > 0: time.sleep(wait)
    key = (P / '.secrets/team_api_key').read_text().strip()
    body = json.dumps(sub, allow_nan=False).encode()
    req = urllib.request.Request(URL, data=body, method='POST', headers={
        'Content-Type': 'application/json', 'Authorization': f'Bearer {key}',
        'User-Agent': 'curl/8.5.0'})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            status, resp = r.status, json.load(r)
    except urllib.error.HTTPError as e:
        status = e.code
        try: resp = json.loads(e.read())
        except Exception: resp = {'raw': 'unparseable'}
    _last[0] = time.time()
    with open(LOG, 'a') as f:
        f.write(json.dumps({'t': t0, 'tag': tag, 'status': status, 'request': sub, 'response': resp}) + '\n')
    return status, resp
