"""Event-driven transfer and CPU-only analysis of the two native training assays.
Start locally from the study root after staging this file on the node. --events uses inotify
on the node, never polls another process or launches model inference.
"""
import ctypes
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]; WORK=ROOT/'agents/ThinkWeight'; OUT=ROOT/'results/ThinkWeight'
STUDENTS=('5ea7dc','397bf0','d13727','466465','9e85d3'); PUBLIC=STUDENTS[:2]


def events():
    libc=ctypes.CDLL(None,use_errno=True); fd=libc.inotify_init1(os.O_CLOEXEC)
    if fd<0 or libc.inotify_add_watch(fd,os.fsencode(OUT),0x80|0x8)<0:raise OSError(ctypes.get_errno(),'inotify')
    todo=[(v,s) for v in ('wvec','profvec') for s in STUDENTS]
    while todo:
        for pair in tuple(todo):
            v,s=pair
            if (OUT/f'{v}_{s}.npz').is_file():print(v,s,flush=True);todo.remove(pair)
        if todo:os.read(fd,65536)
    os.close(fd)


def run():
    remote='/home/team06/wg';env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    done=set();py=ROOT/'.venv/bin/python'
    with subprocess.Popen([ROOT/'bin/node',f'python3 -u {remote}/agents/ThinkWeight/wdir_sync.py --events'],stdout=subprocess.PIPE,text=True) as p:
        for line in p.stdout:
            v,s=line.strip().split();assert v in ('wvec','profvec') and s in STUDENTS
            name=f'{v}_{s}.npz';src=f'gnode:{remote}/results/ThinkWeight/{name}'
            subprocess.run([ROOT/'bin/node-rsync','-a',src,str(OUT)+'/'],check=True,cwd=ROOT)
            if v=='wvec':
                cmds=[[py,WORK/'wdir_score.py',OUT/name],[py,WORK/'dose_isolated.py',s,'--partner',OUT/name]]
            else:
                cmds=[[py,WORK/'wprof_score.py',OUT/name]]
            for cmd in cmds:subprocess.run(cmd,check=True,env=env,cwd=ROOT)
            done.add((v,s));print('WDIR_LOCAL' if v=='wvec' else 'WPROF_LOCAL',s,flush=True)
            if s in PUBLIC and all((v,other) in done for other in PUBLIC):
                evaluator=WORK/('wdir_public_eval.py' if v=='wvec' else 'wprof_public_eval.py')
                if evaluator.is_file():subprocess.run([py,evaluator],check=True,env=env,cwd=ROOT)
                print('PUBLIC_PAIR_LOCAL',v,flush=True)
        if p.wait():raise RuntimeError('remote inotify connection lost')

if __name__=='__main__':events() if sys.argv[1:]==['--events'] else run()
