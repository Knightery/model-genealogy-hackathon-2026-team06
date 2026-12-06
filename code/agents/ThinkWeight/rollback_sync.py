"""Transfer atomically completed rollback LP + coverage from the node. No GPU access.
Run locally from the study root: .venv/bin/python agents/ThinkWeight/rollback_sync.py
Requires this same file staged under /home/team06/wg/agents/ThinkWeight. Node mode uses
Linux inotify, not process/file polling. The computation itself is owned by the orchestrator.
"""
import ctypes
import os
from pathlib import Path
import struct
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results/ThinkWeight'
ORDER=('5ea7dc','397bf0','9e85d3','d13727','466465')


def events():
    libc=ctypes.CDLL(None,use_errno=True); fd=libc.inotify_init1(os.O_CLOEXEC)
    if fd<0: raise OSError(ctypes.get_errno(),'inotify_init1')
    if libc.inotify_add_watch(fd,os.fsencode(OUT),0x8|0x80|0x8000)<0:raise OSError(ctypes.get_errno(),'inotify_add_watch')
    todo=set(ORDER)
    while todo:
        for s in ORDER:
            if s in todo and all((OUT/f'lp_rollback_{s}.{ext}').is_file() for ext in ('jsonl.gz','meta.json')):
                print(s,flush=True);todo.remove(s)
        if not todo:break
        message=os.read(fd,65536);off=0
        while off<len(message):
            _,mask,_,n=struct.unpack_from('iIII',message,off);off+=16+n
            if mask&0x8000:raise RuntimeError('watch removed')
    os.close(fd)


def local():
    remote='/home/team06/wg';env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with subprocess.Popen([ROOT/'bin/node',f'python3 -u {remote}/agents/ThinkWeight/rollback_sync.py --events'],cwd=ROOT,stdout=subprocess.PIPE,text=True) as proc:
        for line in proc.stdout:
            sid=line.strip()
            if sid not in ORDER: raise ValueError('unexpected completion id: '+sid)
            src=f'gnode:{remote}/results/ThinkWeight/lp_rollback_{sid}'
            subprocess.run([ROOT/'bin/node-rsync','-a',src+'.jsonl.gz',src+'.meta.json',str(OUT)+'/'],check=True,cwd=ROOT)
            detail='paired public tables pending' if sid in ORDER[:2] else 'no key evaluation'
            if sid in ORDER[:2]:
                with (OUT/f'rollback_gain_{sid}.md').open('w') as f:
                    subprocess.run([ROOT/'.venv/bin/python',ROOT/'agents/ThinkWeight/rollback_gain.py','--student',sid],check=True,cwd=ROOT,env=env,stdout=f)
                detail='paired public gain tables: results/ThinkWeight/rollback_gain_'+sid+'.md'
            subprocess.run([ROOT/'bin/board','post','--as','ThinkWeight',f'Pulled results/ThinkWeight/lp_rollback_{sid}.jsonl.gz and coverage sidecar; {detail}.'],check=True,cwd=ROOT)
            print('ROLLBACK_SYNCED',sid,detail,flush=True)
        if proc.wait():raise RuntimeError('remote inotify watcher stopped')

if __name__=='__main__':
    events() if sys.argv[1:]==['--events'] else local()
