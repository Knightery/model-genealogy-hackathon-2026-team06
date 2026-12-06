"""Consume atomic FwdGain outputs, one public checkpoint per computation; default: one pass.
Linux --watch SECONDS waits for file close/rename events, not a busy poll. Outputs are
independent of arrival order. Rerun eval_public.py to report separately keyed checks.
"""
import argparse
import ctypes
import os
import select
import time

from forward_read import HERE,P,PUBLIC,run as forward
from gradient_read import run as gradient
from open_read import run as open_style
from paired_read import run as paired


def refresh():
    done=True
    for s in PUBLIC:
        folder=P/'results/FwdGain'; files=[folder/f'lp_{s}.meta.json', folder/f'lp_{s}.jsonl.gz']
        if all(f.is_file() for f in files):
            stamp=max(f.stat().st_mtime for f in files)
            for method,analyze in [('likelihood',lambda:forward(s,400)),('gradient',lambda:gradient(s)),('paired',lambda:paired(s))]:
                out=HERE/f'{method}_{s}.json'
                if not out.exists() or out.stat().st_mtime<stamp: analyze()
        else: done=False
        gen=next((f for d in ('FwdGain','FuncGrad') if (f:=P/f'results/{d}/gen_{s}.json').is_file()),None)
        out=HERE/f'open_{s}.json'
        if gen and (not out.exists() or out.stat().st_mtime<gen.stat().st_mtime):open_style(s)
        if not out.exists(): done=False
    return done


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--watch',type=int,default=0);a=ap.parse_args()
    if a.watch<=0:refresh()
    else:
        libc=ctypes.CDLL(None,use_errno=True);fd=libc.inotify_init1(os.O_CLOEXEC|os.O_NONBLOCK)
        if fd<0:raise OSError(ctypes.get_errno(),'inotify_init1')
        wd=libc.inotify_add_watch(fd,os.fsencode(P/'results/FwdGain'),0x80|0x8) # MOVED_TO | CLOSE_WRITE
        if wd<0:raise OSError(ctypes.get_errno(),'inotify_add_watch')
        deadline=time.monotonic()+a.watch
        try:
            while not refresh():
                if not select.select([fd],[],[],max(0,deadline-time.monotonic()))[0]:break
                os.read(fd,256*1024)
        finally:os.close(fd)
        for key in ['likelihood','gradient','open']:
            print(key,'missing:',[s for s in PUBLIC if not (HERE/f'{key}_{s}.json').exists()],flush=True)
