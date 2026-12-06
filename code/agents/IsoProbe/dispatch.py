#!/usr/bin/env python3
"""Local IsoProbe scheduler. Run from this box: python3 agents/IsoProbe/dispatch.py

--plan is offline. --sync-once adopts/syncs/reports once, without claiming,
launching or posting. Interrupting the controller leaves node jobs and claims
intact; rerun it to reattach. After the scope cut, only new seed-pair jobs
are launched, exclusively on physical GPU 0. Old interrupted full jobs may
resume as IsoProbe_seed_<ID>. Only the two withdrawn-device seed jobs get a
second, separately named attempt. L70 is externally scheduled and sync-only.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import json
import logging
import os
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NODE = Path('/home/team06/wg')
PYTHON = '/home/team06/model-genealogy/.venv/bin/python'
SCRIPT = 'agents/IsoProbe/dispatch.py'
SAMPLE = 'agents/IsoProbe/sample.py'
OUT = ROOT / 'results/IsoProbe'
LOG = logging.getLogger('dispatch')
GPUS = (0,)
MIGRATING = {'81ae97', '9c7723'}  # Operator-stopped seed workers on GPUs 1 and 2.
SEEDS = frozenset(('s1', 's2'))
LEGACY = {'9e85d3', 'd13727'}  # Historical five-job final manifests.
GROUPS = {
    'O21': '9e85d3 d13727 5ea7dc 397bf0 466465',
    'A9': 'de732c 9bce30 7bfc48 627607 f4d6b9',
    'L70': '9a2b75 fb32c4 fe289b',
    'G12': '1332fa 378bfb d0f25b c6777c 7bb2db',
    'G31': 'f1321c fc7a68 d3b383 13b7fe f1a05b 379dbc 7713b7 bf24be',
}
FILES = {'ident': 'ident_{}.json', 'identlp': 'identlp_{}.json', 'persist': 'persist_{}_k12.json',
         's1': 'gen_{}_s1.json', 's2': 'gen_{}_s2.json', 'probe': 'gen_{}_probe.json'}
ID = re.compile(r'[0-9a-f]{6}')


def targets():
    order = {i: f for f, ids in GROUPS.items() for i in ids.split()}
    # Project the input outside this process: no stage evidence or labels enter dispatch.
    ids = subprocess.check_output(['jq', '-er', '.[] | select(.family == "G12") | .child',
                                   str(ROOT / 'results/Main/stages_best.json')], text=True)
    for i in ids.splitlines():
        if not ID.fullmatch(i) or order.setdefault(i, 'G12') != 'G12':
            raise ValueError(f'invalid or conflicting G12 ID {i!r}')
    return order


def command(i, family, devices):
    return (f'cd {NODE} && source env.sh && CUDA_VISIBLE_DEVICES={devices} '
            f'{PYTHON} -u {SAMPLE} {i} --family {family} --seed 0 --seeds-only')


# Node side. No torch imports. Use the site's detached job convention so
# pre-existing jobs, including their startup interval before CUDA allocation,
# and jobs whose SSH start acknowledgment was lost all have the same identity.
def workers():
    live, seed_attempts = {}, set()
    uid = os.getuid()
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            if proc.stat().st_uid != uid:
                continue
            args = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            for n, arg in enumerate(args[:-1]):
                if arg in (SAMPLE, str(NODE / SAMPLE)) and ID.fullmatch(args[n+1]):
                    i = args[n+1]
                    try:
                        env = (proc / 'environ').read_bytes().split(b'\0')
                        mask = next(x.split(b'=', 1)[1] for x in env if x.startswith(b'CUDA_VISIBLE_DEVICES='))
                        live[i] = [int(g) for g in mask.split(b',')]
                    except (OSError, ValueError, StopIteration):
                        live[i] = list(GPUS)  # Unknown mask: never assume a GPU is free.
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass  # Exited or hidden; named job PID files are also checked below.
    for path in (NODE / 'logs').glob('IsoProbe_*.*'):
        m = re.fullmatch(r'IsoProbe_(seed_(?:resume_)?)?([0-9a-f]{6})\.(pid|log)', path.name)
        if not m:
            continue
        seed, i, suffix = m.groups()
        if seed:
            seed_attempts.add(path.stem)
        if suffix != 'pid' or i in live:
            continue
        # During job start its shell is live before the python child appears.
        # A PID file by itself is not liveness evidence (PID reuse, zombies).
        try:
            pid = int(path.read_text().strip())
            cmd = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except (FileNotFoundError, ProcessLookupError, ValueError):
            continue
        except PermissionError:
            live[i] = list(GPUS)
            continue
        if f'{SAMPLE} {i} ' in cmd:
            mask = re.search(r'CUDA_VISIBLE_DEVICES=([0-9]+(?:,[0-9]+)*)\b', cmd)
            live[i] = list(map(int, mask[1].split(','))) if mask else list(GPUS)
    return live, seed_attempts


def idle(g):
    """Fail closed, independently per physical GPU. Allow only driver bookkeeping."""
    try:
        text = subprocess.check_output(['nvidia-smi', '-i', str(g),
            '--query-gpu=index,utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
            text=True, timeout=4, stderr=subprocess.PIPE)
        index, util, used = map(int, text.strip().split(','))
        quiet = 0 <= used <= 4
        if util == 0 and 4 < used < 2400:
            # Accelerate initialized CUDA contexts on *all* physical devices
            # for FwdGain, though its worker's actual map is --gpu 0,7.
            apps = subprocess.check_output(['nvidia-smi','-i',str(g),'--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=4).strip().splitlines()
            quiet = bool(apps)
            for row in apps:
                pid, mem = (int(x) for x in row.split(','))
                proc = Path('/proc')/str(pid)
                args = (proc/'cmdline').read_bytes().decode().split('\0')
                env = (proc/'environ').read_bytes().split(b'\0')
                if ('fwd.py' not in args or '--gpu' not in args or mem>600 or any(x.startswith(b'CUDA_VISIBLE_DEVICES=') for x in env)):
                    quiet=False
                    break
                if str(g) in args[args.index('--gpu')+1].split(','):
                    quiet=False
                    break
        return {'idle':index==g and util==0 and quiet,'util_pct':util,'used_MiB':used}
    except (ValueError, IndexError, OSError, subprocess.SubprocessError) as e:
        return {'idle': False, 'error': str(e)}


def on_node(action, *args):
    if ROOT != NODE or Path.cwd() != NODE:
        raise ValueError('node operations require the node copy under /home/team06/wg')
    if action == 'snapshot':
        live, seed_attempts = workers()
        meta, errors = {}, {}
        for p in OUT.glob('meta_*.json'):
            i = p.stem.removeprefix('meta_')
            try:
                meta[i] = json.loads(p.read_bytes())
            except (ValueError, OSError) as e:
                errors[i] = str(e)
        return dict(live=live, seed_attempts=sorted(seed_attempts), meta=meta, errors=errors)
    devices = list(map(int, args[-1].split(',')))
    if not devices or set(devices) - set(GPUS) or len(set(devices)) != len(devices):
        raise ValueError('invalid physical GPU selection')
    if action == 'idle':
        with ThreadPoolExecutor(len(devices)) as pool:
            return dict(zip(devices, pool.map(idle, devices)))
    if action != 'start' or len(args) != 3:
        raise ValueError('unexpected node operation')
    i, fam, mask = args
    if not ID.fullmatch(i) or i in GROUPS['L70'].split() or fam not in GROUPS or fam == 'L70' or len(devices) != 1:
        raise ValueError('invalid launch')
    # Serialize check-and-detach even if an SSH response timed out while its
    # remote process was still running. Never remove a pid file to force start.
    with (HERE / '.start.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        live, seed_attempts = workers()
        if i in live:
            return {'started': False, 'reason': 'already running'}
        mp = OUT / f'meta_{i}.json'
        m = json.loads(mp.read_bytes()) if mp.exists() else {}
        if m and (m['id'] != i or m['family'] != fam):
            raise ValueError('conflicting checkpoint identity')
        name = seed_job_name(i, m, seed_attempts)
        if name is None:
            return {'started': False, 'reason': 'already finished or seed attempt exhausted'}
        if set(devices).intersection(g for gpu_set in live.values() for g in gpu_set):
            return {'started': False, 'reason': 'reserved by live sampler'}
        checks = {g: idle(g) for g in devices}  # Last operation before detaching.
        if not all(v['idle'] for v in checks.values()):
            return {'started': False, 'smi': checks}
        cmd = command(i, fam, mask)
        ack = subprocess.check_output([str(NODE / 'bin/job'), 'start', name, cmd], text=True, timeout=12)
        return {'started': True, 'name': name, 'command': cmd, 'smi': checks, 'ack': ack.strip()}


# Controller side. Every external command is bounded; no job wait, no killing
# worker processes, and no blocking on a worker's exit status.
def run(argv, *, data=None, timeout=30):
    LOG.debug('exec %s', shlex.join(argv))
    r = subprocess.run(argv, cwd=ROOT, input=data, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f'{shlex.join(argv)}: exit {r.returncode}: {(r.stderr or r.stdout).strip()[-800:]}')
    return r.stdout


def remote(*args):
    cmd = f'cd {NODE} && ' + shlex.join([PYTHON, SCRIPT, '_node', *args])
    return json.loads(run(['bin/node', cmd]))


def board_state():
    coord = ROOT / 'coord'
    with (coord / '.lock').open('r') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        claims = json.loads((coord / 'claims.json').read_bytes())
        events = [json.loads(x) for x in (coord / 'board.jsonl').read_text().splitlines() if x]
    return claims, events


def claim_usable(claims, g):
    return g in GPUS and claims.get(f'gpu:{g}', {}).get('who') in (None, 'IsoProbe')


def authorized(events):
    # GLMPOC holds the claims for FwdGain. Its board release itself is an
    # announcement; a separate explicit FwdGain post is equally authoritative.
    allowed = set()
    for e in events:
        if e['who'] not in ('FwdGain', 'GLMPOC'):
            continue
        match = re.match(r'^(claimed|released) gpu:(0)(?:$|[ .,:;])', e['text'].strip())
        if not match:
            continue
        verb, g = match[1], int(match[2])
        if verb == 'claimed' and e['kind'] == 'claim':
            allowed.discard(g)
        elif verb == 'released' and e['kind'] in ('post', 'claim'):
            allowed.add(g)
    return allowed


def seed_job_name(i, meta, receipts):
    """Called both when planning and under the node launch lock. Old full-run
    logs don't consume a seed attempt; a named resume can be consumed once.
    """
    if not isinstance(meta, dict) or meta.get('complete'):
        return None
    first, resume = f'IsoProbe_seed_{i}', f'IsoProbe_seed_resume_{i}'
    if resume in receipts:
        return None
    if first not in receipts and meta.get('scope') != 'seeds-only':
        return first
    return resume if i in MIGRATING else None


def board(verb, arg):
    msg = run(['bin/board', verb, '--as', 'IsoProbe', arg], timeout=10)
    LOG.info('board %s %s %s', verb, arg, msg.strip())


def prompt_sets():
    data = ROOT / 'agents/FuncGrad/data/prompts'
    all_rows = json.loads((data / 'all.json').read_bytes())
    caps, forced = Counter(), set()
    teachers = 'large beam inkling muse ergo maverick large3 nemotron'.split()
    for p in all_rows:
        caps[p['cap']] += 1
        if caps[p['cap']] <= 20:
            forced.update((p['id'], t) for t in teachers)
    return {'ident': Counter({p['id']: 8 for p in json.loads((HERE/'identity.json').read_bytes())}),
            'persist': forced, 's1': Counter(p['id'] for p in all_rows), 's2': Counter(p['id'] for p in all_rows),
            'probe': Counter(p['id'] for p in json.loads((data/'probe.json').read_bytes()))}


def job_path(i, k, job):
    directory = ROOT / 'results/FuncGrad' if k == 'probe' and job.get('skipped') else OUT
    return directory / FILES[k].format(i)


def verify_rows(i, jobs, expected):
    for k, job in jobs.items():
        path = job_path(i, k, job)
        rows = json.loads(path.read_bytes())
        if not isinstance(rows, list) or len(rows) != job['rows']:
            raise ValueError(f'{path.name}: row count mismatch')
        if k == 'identlp':
            counts = Counter(r['id'] for r in rows)
            stems = {r['stem'] for r in rows}
            names = {r['candidate'] for r in rows}
            triples = {(r['id'], r['stem'], r['candidate']) for r in rows}
            if (counts != {p: 115 for p in expected['ident']} or len(stems) != 5 or len(names) != 23 or
                    len(triples) != len(rows) or not all(isinstance(r['prompt'], str) and
                    isinstance(r['token_id'], int) and r['token_id'] >= 0 and math.isfinite(r['logprob']) and
                    r['logprob'] <= 0 and 'text' not in r for r in rows)):
                raise ValueError(f'{path.name}: incomplete or malformed next-token grid')
            continue
        if not all(isinstance(r['text'], str) for r in rows):
            raise ValueError(f'{path.name}: missing text')
        if k == 'persist':
            pairs = {(r['id'], r['teacher']) for r in rows}
            if (len(pairs) != len(rows) or not pairs <= expected[k] or
                    len(pairs) + job.get('short_source', 0) != len(expected[k])):
                raise ValueError(f'{path.name}: missing or duplicate forced-openers')
        elif Counter(r['id'] for r in rows) != expected[k]:
            raise ValueError(f'{path.name}: missing or duplicate prompt rows')


def sync(i, fam, meta, previous, expected):
    """Pull only immutable committed outputs; install the corresponding metadata LAST.

    In particular, don't fetch a newer (possibly complete) meta file halfway
    through the transfer of an older partial snapshot.
    """
    if meta['id'] != i or meta['family'] != fam or type(meta['complete']) != bool:
        raise ValueError('checkpoint identity or complete marker mismatch')
    jobs = meta['jobs']
    if not isinstance(jobs, dict) or jobs.keys() - FILES.keys():
        raise ValueError('invalid job manifest')
    needed = SEEDS if meta.get('scope') == 'seeds-only' else FILES.keys()
    missing = needed - jobs.keys()
    if meta['complete'] and missing and not (i in LEGACY and missing == {'identlp'}):
        raise ValueError('incomplete final manifest')
    mp = OUT / f'meta_{i}.json'
    transfer, extras = [], []
    for k, job in jobs.items():
        filename = FILES[k].format(i)
        if job['file'] != filename or (job.get('skipped') and k != 'probe'):
            raise ValueError(f'unexpected {k} filename/skip')
        path = job_path(i, k, job)
        if path.parent == OUT and (meta['complete'] or previous.get('jobs', {}).get(k) != job or not path.is_file()):
            (transfer if k in needed else extras).append(filename)
    required = {k: job for k, job in jobs.items() if k in needed}
    if not previous and mp.is_file():
        # Local manifest was installed last. Reuse its files only if it is an
        # exact snapshot match and the committed rows are still available.
        try:
            if json.loads(mp.read_bytes()) == meta and all(job_path(i, k, j).is_file() for k, j in jobs.items()):
                verify_rows(i, required, expected)
                return
        except (OSError, KeyError, TypeError, ValueError):
            pass  # Re-fetch invalid local data rather than marking it done.
    if transfer:
        run(['bin/node-rsync', '-ac', '--files-from=-', f'gnode:{NODE}/results/IsoProbe/', str(OUT)+'/'],
            data='\n'.join(transfer)+'\n', timeout=60)
    if extras:
        # Retain any committed output from the old run; a dropped optional
        # artifact is not required to publish the *seed pair*.
        run(['bin/node-rsync', '-ac', '--ignore-missing-args', '--files-from=-', f'gnode:{NODE}/results/IsoProbe/', str(OUT)+'/'],
            data='\n'.join(extras)+'\n', timeout=60)
    verify_rows(i, required, expected)
    tmp = mp.with_suffix('.sync-tmp')
    tmp.write_text(json.dumps(meta, ensure_ascii=False)+'\n')
    tmp.replace(mp)


def next_job(order, pending, live, free):
    # Main owns the L70 launches; this controller only pulls their outputs.
    first = next((i for i in pending if order[i] != 'L70'), None)
    return (first, free[:1]) if first and free else None


class Controller:
    def __init__(self, order, args):
        self.order, self.args = order, args
        self.expected = prompt_sets()
        self.synced = {}
        self.report_due = False
        self.reported_failures = {}

    def tick(self):
        state = remote('snapshot')
        live, meta = state['live'], state['meta']
        receipts = set(state['seed_attempts'])
        attempted = {i for i in self.order if seed_job_name(i, meta.get(i, {}), receipts) is None}
        for i, fam in self.order.items():
            if i not in meta or (i in self.synced and meta[i] == self.synced[i]):
                continue
            try:
                sync(i, fam, meta[i], self.synced.get(i, {}), self.expected)
            except (RuntimeError, subprocess.SubprocessError, OSError, ValueError, TypeError, KeyError) as e:
                LOG.error('sync %s: %s', i, e)
                self.synced.pop(i, None)
                continue
            if meta[i].get('command') != self.synced.get(i, {}).get('command'):
                LOG.info('worker %s recorded command: %s', i, meta[i]['command'])
            self.synced[i] = meta[i]
            self.report_due = True
            LOG.info('synced %s %s jobs=%s complete=%s', fam, i, ','.join(meta[i]['jobs']), meta[i]['complete'])
        if self.report_due:
            try:
                run(['python3', 'agents/IsoProbe/report.py'], timeout=45)
                self.report_due = False
            except (OSError, RuntimeError, subprocess.SubprocessError) as e:
                LOG.error('report: %s', e)
        done = {i for i, m in self.synced.items() if m['complete'] and m == meta.get(i) and
                (SEEDS if m.get('scope') == 'seeds-only' else FILES.keys()) <= m['jobs'].keys()}
        remote_final = {i for i, m in meta.items() if isinstance(m, dict) and m.get('complete') is True}
        failures = {i: 'seed attempt exited without final metadata; inspect IsoProbe_seed job log' for i in attempted
                    if self.order.get(i) != 'L70' and i not in live and i not in remote_final}
        failures.update(state['errors'])
        for i in failures:
            if failures[i] != self.reported_failures.get(i):
                LOG.error('%s: %s', i, failures[i])
        self.reported_failures = failures
        if self.args.sync_once:
            return 0 if not self.report_due and all(meta[i] == self.synced.get(i) for i in meta) and not state['errors'] else 1

        claims, events = board_state()
        posted = {e['text'] for e in events if e['who'] == 'IsoProbe' and e['kind'] == 'post'}
        batches = [(fam, set(ids.split())) for fam, ids in GROUPS.items()]
        remaining = {i for i, f in self.order.items() if f == 'G12'} - set(GROUPS['G12'].split())
        if remaining:
            batches.append(('G12', remaining))
        for fam, ids in batches:
            if not ids <= done or self.report_due:
                continue
            products = ('gen_s1,s2' if any(self.synced[i].get('scope') == 'seeds-only' for i in ids)
                        else 'ident/persist/gen_s1,s2/probe')
            line = f'published results/IsoProbe: {fam} {products} for {len(ids)} checkpoints'
            if line not in posted:
                for i in ids:
                    try:
                        if json.loads((OUT / f'meta_{i}.json').read_bytes()) != self.synced[i]:
                            raise ValueError('local manifest changed since sync')
                        jobs = self.synced[i]['jobs']
                        verify_rows(i, {k: jobs[k] for k in SEEDS} if products == 'gen_s1,s2' else jobs, self.expected)
                    except (KeyError, TypeError, ValueError, OSError) as e:
                        LOG.error('withholding %s: %s: %s', fam, i, e)
                        self.synced.pop(i)
                        done.remove(i)
                        break
                else:
                    board('post', line)  # The board line itself is the durable publication receipt.
        local_ids = {i for i, f in self.order.items() if f != 'L70'}
        unavailable = remote_final | attempted | set(live) | set(state['errors'])
        pending = sorted((i for i in self.order if i in local_ids and i not in unavailable),
                         key=lambda i: self.order[i] != 'G31')  # Stable within family.
        cutoff = time.time() >= self.args.stop_launch_at
        if not local_ids.intersection(live) and (not pending or cutoff):
            # Return the pool as soon as the last local worker drains. External
            # L70 progress, verification and publication never require a claim.
            for g in GPUS:
                if claims.get(f'gpu:{g}', {}).get('who') == 'IsoProbe':
                    board('release', f'gpu:{g}')
            unresolved = self.order.keys() - done - failures.keys()
            if not self.report_due and (not unresolved or (cutoff and not live and not (remote_final - done))):
                return int(len(done) != len(self.order))
            return None
        allowed = authorized(events)
        busy = {g for gs in live.values() for g in gs}
        eligible = [g for g in GPUS if g in allowed and g not in busy and claim_usable(claims, g)]
        if not eligible or not pending or cutoff:
            return None
        readings = remote('idle', ','.join(map(str, eligible)))
        free = [g for g in eligible if readings[str(g)]['idle']]
        for g in eligible:
            if 'error' in readings[str(g)]:
                LOG.warning('gpu:%d unavailable: %s', g, readings[str(g)]['error'])
        while (choice := next_job(self.order, pending, live, free)):
            i, devices = choice
            # Reconcile current ownership and release evidence before each launch.
            fresh, events = board_state()
            for g in devices:
                try:
                    if g not in authorized(events) or not claim_usable(fresh, g):
                        raise RuntimeError('device not authorized or claimed by a different owner')
                    if f'gpu:{g}' not in fresh:
                        board('claim', f'gpu:{g}')
                except (OSError, RuntimeError, subprocess.SubprocessError) as e:
                    LOG.warning('gpu:%d unavailable: %s', g, e)
                    free.remove(g)
                    break
            else:
                mask = ','.join(map(str, devices))
                if time.time() >= self.args.stop_launch_at:
                    return None
                LOG.info('launch request %s', command(i, self.order[i], mask))
                try:
                    reply = remote('start', i, self.order[i], mask)
                    LOG.info('node %s: %s', i, reply)
                except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as e:
                    LOG.error('uncertain start %s: %s; reconcile on next snapshot', i, e)
                    # Conservatively reserve this ID and mask until rediscovery,
                    # but let other idle devices and running workers progress.
                    reply = {'started': True}
                free = [g for g in free if g not in devices]
                if reply['started']:
                    live[i] = devices
                pending.remove(i)  # On refusal, reconsider after reconciling its ID/mask next tick.
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--plan', action='store_true', help='print ID/family order only; no I/O on node or board')
    ap.add_argument('--sync-once', action='store_true', help='pull committed job files once; no claim, post or launch')
    ap.add_argument('--interval', type=int, default=12, help='seconds between reconciliation passes')
    ap.add_argument('--stop-launch-at', default='2026-12-06T00:15:00+00:00', help='offset-aware ISO timestamp; drain detached jobs after cutoff')
    args = ap.parse_args()
    order = targets()
    if args.plan:
        for i, fam in order.items():
            print(f'{fam}\t{i}')
        return 0
    end = datetime.fromisoformat(args.stop_launch_at.replace('Z', '+00:00'))
    if args.interval < 1 or end.tzinfo is None:
        ap.error('interval must be positive and cutoff must specify a time zone')
    args.stop_launch_at = end.timestamp()
    OUT.mkdir(parents=True, exist_ok=True)
    with (HERE / '.dispatch.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            ap.exit(2, 'Another IsoProbe controller is active.\n')
        os.environ['TZ'] = 'America/Los_Angeles'
        time.tzset()
        logging.basicConfig(level=logging.DEBUG, format='%(asctime)s %(levelname)s %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S %Z', handlers=[logging.FileHandler(HERE/'dispatch.log'), logging.StreamHandler()])
        LOG.info('controller start: %s', shlex.join(sys.argv))
        # Deploy only our helper. Never replace a running worker or its inputs.
        run(['bin/node-rsync', '-ac', SCRIPT, f'gnode:{NODE}/{SCRIPT}'])
        controller = Controller(order, args)
        while True:
            try:
                code = controller.tick()
                if code is not None:
                    return code
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
                LOG.error('reconciliation: %s', e)
                if args.sync_once:
                    return 1
            time.sleep(args.interval)


if __name__ == '__main__':
    if sys.argv[1:2] == ['_node']:
        print(json.dumps(on_node(*sys.argv[2:])))
    else:
        sys.exit(main())
